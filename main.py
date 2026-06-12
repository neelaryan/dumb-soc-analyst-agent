import asyncio
import hmac
import json
import os
import platform
import re
import shutil
import sqlite3
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chainlit as cl
import httpx
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer
from chainlit.types import ThreadDict
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.stdio import (
    StdioServerParameters,
    get_default_environment,
    stdio_client,
)
from openai import AsyncOpenAI, RateLimitError


ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env", override=True)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MAX_TOOL_ROUNDS = 100
RATE_LIMIT_COOLDOWN = 61.0  # seconds; minimum bench time after a 429
TOOLBOX_VERSION = "1.3.0"
TOOLBOX_DIR = ROOT / "toolbox"
MCP_CONFIG_PATH = ROOT / "mcp.json"
MCP_EXAMPLE_PATH = ROOT / "mcp.json.example"
SYSTEM_PROMPT = """
You are a concise prototype AI agent for DFIR learning workflows.
Help the user reason through artifacts, log data, commands, and next steps.
Use the connected log-search MCP tools when the user asks about available
streams, tables, schemas, log events, or data-backed investigation questions.
When information is missing, ask a focused follow-up question.
"""


def env(name: str) -> str:
    return os.getenv(name, "").strip()


def find_uvx() -> str:
    path = shutil.which("uvx") or shutil.which("uvx.exe")
    if not path:
        raise RuntimeError("`uvx` not found in PATH. Install uv from https://docs.astral.sh/uv/.")
    return path


def toolbox_binary_url() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "amd64"
    base = f"https://storage.googleapis.com/mcp-toolbox-for-databases/v{TOOLBOX_VERSION}"
    if system == "windows":
        return f"{base}/windows/{arch}/toolbox.exe"
    if system == "darwin":
        return f"{base}/darwin/{arch}/toolbox"
    if system == "linux":
        return f"{base}/linux/{arch}/toolbox"
    raise RuntimeError(f"Unsupported OS for toolbox auto-download: {system}.")


def toolbox_binary_path() -> Path:
    name = "toolbox.exe" if platform.system().lower() == "windows" else "toolbox"
    return TOOLBOX_DIR / name


def ensure_toolbox_binary() -> Path:
    path = toolbox_binary_path()
    if path.exists():
        return path
    TOOLBOX_DIR.mkdir(parents=True, exist_ok=True)
    url = toolbox_binary_url()
    print(f"Downloading BigQuery MCP toolbox v{TOOLBOX_VERSION} from {url} ...")
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with path.open("wb") as fh:
                for chunk in response.iter_bytes(chunk_size=64 * 1024):
                    fh.write(chunk)
    if platform.system().lower() != "windows":
        path.chmod(path.stat().st_mode | 0o111)
    return path


@dataclass
class Provider:
    """One LLM backend. Every target (two Gemini keys, Groq, OpenRouter)
    exposes an OpenAI-compatible API, so they all run through AsyncOpenAI.
    `cooled_until` is a time.monotonic() deadline set when the provider returns
    HTTP 429; the provider is skipped during selection until that deadline
    passes. Gemini A/B share GEMINI_MODEL per the chosen config."""

    name: str
    key_env: str
    base_url: str
    model_env: str
    default_model: str
    cooled_until: float = 0.0

    def api_key(self) -> str:
        return env(self.key_env)

    def is_configured(self) -> bool:
        return bool(self.api_key())

    def model(self) -> str:
        return env(self.model_env) or self.default_model

    def client(self) -> AsyncOpenAI:
        return AsyncOpenAI(api_key=self.api_key(), base_url=self.base_url)

    def is_available(self, now: float) -> bool:
        return self.is_configured() and self.cooled_until <= now

    def bench(self, seconds: float) -> None:
        self.cooled_until = time.monotonic() + seconds


@dataclass
class TurnStats:
    """Accumulates token counts and LLM wall-clock time across all completion
    calls in one user turn (a turn can span several tool rounds).

    Token accounting:
    - final_prompt_tokens: only the LAST call's prompt_tokens. Summing across
      rounds would balloon into the millions, since each round re-sends the full
      growing context; the final call's value is the real input the model saw to
      produce the answer.
    - total_completion_tokens: summed across rounds (all generated output counts).
    - total_reasoning_tokens: summed across rounds. This is a SUB-bucket of
      completion_tokens, so the visible "out" = completion - reasoning.
    - elapsed_seconds: summed LLM generation wall time only (measured around the
      create() await); tool/MCP latency is excluded.
    - has_usage: True once any call returns usage; drives the provider-only
      footer fallback when no backend reports usage.

    Throughput uses total_completion_tokens (reasoning included) over
    elapsed_seconds, since the model generated every one of those tokens.
    """

    final_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_reasoning_tokens: int = 0
    elapsed_seconds: float = 0.0
    has_usage: bool = False

    def record(self, response: Any, elapsed: float) -> None:
        """Merge one successful completion response into the accumulator."""
        self.elapsed_seconds += elapsed
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        self.has_usage = True
        self.final_prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        self.total_completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        details = getattr(usage, "completion_tokens_details", None)
        if details is not None:
            self.total_reasoning_tokens += getattr(details, "reasoning_tokens", 0) or 0


# Fallback order: try top-down, always preferring the highest entry whose
# cooldown has passed. Once #1/#2 recover they are preferred again (round-robin
# back to the top), so #3/#4 are only used while the Geminis are benched.
PROVIDERS: list[Provider] = [
    Provider("Gemini A", "GEMINI_API_KEY", GEMINI_BASE_URL, "GEMINI_MODEL", "gemini-3.1-pro-preview"),
    Provider("Gemini B", "GEMINI_API_KEY_B", GEMINI_BASE_URL, "GEMINI_MODEL", "gemini-3.1-pro-preview"),
    Provider("Groq", "GROQ_API_KEY", GROQ_BASE_URL, "GROQ_MODEL", "openai/gpt-oss-120b"),
    Provider("OpenRouter", "OPENROUTER_API_KEY", OPENROUTER_BASE_URL, "OPENROUTER_MODEL", "qwen/qwen3.7-max"),
]


class AllProvidersBusy(RuntimeError):
    """Raised when every configured provider is currently rate-limited."""

    def __init__(self, retry_after: float) -> None:
        self.retry_after = retry_after
        super().__init__(
            "All configured LLM providers are rate-limited. "
            f"Try again in about {int(retry_after) + 1}s."
        )


def configured_providers() -> list[Provider]:
    return [p for p in PROVIDERS if p.is_configured()]


def select_provider() -> Provider | None:
    """Highest-priority provider whose cooldown has elapsed, or None if all
    configured providers are currently benched."""
    now = time.monotonic()
    for provider in PROVIDERS:
        if provider.is_available(now):
            return provider
    return None


def cooldown_for(exc: RateLimitError) -> float:
    """Bench duration after a 429. Honors the server's Retry-After header when
    present, but never below RATE_LIMIT_COOLDOWN. Both 'request exceeded' and
    'token exceeded' rate limits are treated the same way (61s minimum)."""
    header = ""
    response = getattr(exc, "response", None)
    if response is not None:
        header = response.headers.get("retry-after", "") or ""
    try:
        hinted = float(header)
    except ValueError:
        hinted = 0.0
    return max(hinted, RATE_LIMIT_COOLDOWN)


def get_provider_status() -> str:
    parts = [
        f"{p.name}: {'configured' if p.is_configured() else 'missing'}"
        for p in PROVIDERS
    ]
    return "Providers: " + ", ".join(parts) + "."


_ENV_PLACEHOLDER = re.compile(r"\$\{([^}]+)\}")


def expand_env(value: Any) -> Any:
    """Recursively replace ${VAR} placeholders with values from the environment
    (.env is loaded into os.environ at import). Lets mcp.json keep secrets out of
    the file itself: write "${OO_PASSWORD}" and the real value comes from .env."""
    if isinstance(value, str):
        return _ENV_PLACEHOLDER.sub(lambda m: os.getenv(m.group(1), ""), value)
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    return value


def load_mcp_servers() -> dict[str, Any]:
    """Read the "mcpServers" map from mcp.json. This file is the single source of
    truth for which MCP servers the app connects to, so adding or removing a
    server there is all it takes (it applies on the next chat). Returns {} if the
    file is missing or malformed."""
    try:
        data = json.loads(MCP_CONFIG_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}
    servers = data.get("mcpServers", {})
    return servers if isinstance(servers, dict) else {}


def ensure_mcp_json() -> None:
    """Seed a local mcp.json from the committed mcp.json.example on first run.
    After that the file is yours to hand-edit; the app never overwrites it."""
    if MCP_CONFIG_PATH.exists() or not MCP_EXAMPLE_PATH.exists():
        return
    MCP_CONFIG_PATH.write_text(
        MCP_EXAMPLE_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )


def prepare_command(command: str) -> str:
    """Resolve convenience command names to real executables: "uvx" -> the uvx on
    PATH; "toolbox" -> the BigQuery toolbox binary (auto-downloaded if missing).
    Any other command is returned unchanged."""
    stem = Path(command).stem.lower()
    if stem == "uvx":
        return find_uvx()
    if stem == "toolbox":
        return str(ensure_toolbox_binary())
    return command


@dataclass
class McpEndpoint:
    name: str
    session: ClientSession
    tools: list[Any]


async def connect_stdio_mcp(
    name: str,
    stack: AsyncExitStack,
    command: str,
    args: list[str],
    server_env: dict[str, str],
) -> McpEndpoint:
    full_env = get_default_environment()
    full_env.update(server_env)
    read_stream, write_stream = await stack.enter_async_context(
        stdio_client(
            StdioServerParameters(command=command, args=args, env=full_env)
        )
    )
    session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
    await session.initialize()
    tools = (await session.list_tools()).tools
    return McpEndpoint(name=name, session=session, tools=tools)


async def connect_configured_mcp(
    name: str, spec: dict[str, Any], stack: AsyncExitStack
) -> McpEndpoint:
    """Connect one server defined in mcp.json. ${VAR} placeholders are expanded
    from the environment; env entries that resolve to empty are dropped (so an
    unset optional like GOOGLE_APPLICATION_CREDENTIALS is simply omitted)."""
    command = prepare_command(expand_env(spec.get("command", "")))
    if not command:
        raise RuntimeError(f"server `{name}` has no `command`.")
    args = expand_env(spec.get("args") or [])
    server_env = {
        key: val
        for key, val in expand_env(spec.get("env") or {}).items()
        if val != ""
    }
    return await connect_stdio_mcp(
        name, stack, command=command, args=args, server_env=server_env
    )


ensure_mcp_json()


# ---------------------------------------------------------------------------
# Chat history / thread persistence.
# Enabled only when CHAINLIT_AUTH_SECRET is set, since Chainlit's thread-history
# sidebar requires both an authenticated user and a configured data layer.
# ---------------------------------------------------------------------------
DEFAULT_DATABASE_URL = "sqlite+aiosqlite:///./chat_history.db"


def _sqlite_db_path(url: str) -> Path:
    raw = url.split(":///", 1)[1]
    path = Path(raw)
    return path if path.is_absolute() else (ROOT / raw).resolve()


def database_conninfo() -> str:
    url = env("DATABASE_URL") or DEFAULT_DATABASE_URL
    if url.startswith("sqlite"):
        return f"sqlite+aiosqlite:///{_sqlite_db_path(url).as_posix()}"
    return url


def init_chat_history_db() -> None:
    """Create the Chainlit data-layer tables in the SQLite file if missing."""
    url = env("DATABASE_URL") or DEFAULT_DATABASE_URL
    if not url.startswith("sqlite"):
        return  # non-SQLite backends are expected to be provisioned externally
    db_path = _sqlite_db_path(url)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema = (ROOT / "schema.sql").read_text(encoding="utf-8")
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(schema)
        # Idempotent migrations: add columns introduced after the table was first
        # created. SQLite has no ADD COLUMN IF NOT EXISTS, so we swallow the error
        # when the column already exists. Without "autoCollapse", every cl.Step
        # INSERT fails silently (Chainlit's Step.to_dict always emits it), so tool
        # and reasoning steps never persist.
        for ddl in ['ALTER TABLE steps ADD COLUMN "autoCollapse" BOOLEAN']:
            try:
                conn.execute(ddl)
            except sqlite3.OperationalError:
                pass  # column already exists
        conn.commit()
    finally:
        conn.close()


if env("CHAINLIT_AUTH_SECRET"):
    init_chat_history_db()

    @cl.password_auth_callback
    def auth_callback(username: str, password: str) -> cl.User | None:
        expected_user = env("APP_USERNAME") or "admin"
        expected_pass = env("APP_PASSWORD") or "demo"
        user_ok = hmac.compare_digest(username, expected_user)
        pass_ok = hmac.compare_digest(password, expected_pass)
        if user_ok and pass_ok:
            return cl.User(identifier=username, metadata={"role": "analyst"})
        return None

    @cl.data_layer
    def get_data_layer() -> SQLAlchemyDataLayer:
        return SQLAlchemyDataLayer(conninfo=database_conninfo())


async def setup_log_mcps() -> str:
    """Connect to every configured MCP inside a single owner task so the anyio
    cancel scopes are entered and exited in the same task (Chainlit runs
    on_chat_start and on_chat_end in different tasks, which otherwise triggers
    "Attempted to exit cancel scope in a different task"). The owner task opens
    the connections, signals readiness, then waits for a close signal before
    tearing everything down. Returns a status line summarising what connected.
    """
    ready = asyncio.Event()
    close = asyncio.Event()
    result: dict[str, Any] = {
        "status": "Log MCP: setup did not complete.",
        "tool_routes": {},
        "all_tools": [],
    }

    async def owner() -> None:
        statuses: list[str] = []
        try:
            async with AsyncExitStack() as stack:
                endpoints: list[McpEndpoint] = []
                for name, spec in load_mcp_servers().items():
                    try:
                        ep = await connect_configured_mcp(name, spec, stack)
                        endpoints.append(ep)
                        statuses.append(f"{name}: {len(ep.tools)} tools")
                    except Exception as exc:
                        statuses.append(f"{name}: `{type(exc).__name__}: {exc}`")

                tool_routes: dict[str, ClientSession] = {}
                all_tools: list[Any] = []
                for ep in endpoints:
                    for tool in ep.tools:
                        if tool.name in tool_routes:
                            print(f"warning: tool name `{tool.name}` collides across MCPs.")
                        tool_routes[tool.name] = ep.session
                        all_tools.append(tool)

                result["tool_routes"] = tool_routes
                result["all_tools"] = all_tools
                result["status"] = "Log MCP: " + (
                    " | ".join(statuses)
                    if statuses
                    else "no servers configured in mcp.json."
                )
                ready.set()

                if endpoints:
                    await close.wait()
        finally:
            # Ensure the awaiter is released even if connect/teardown raises.
            ready.set()

    task = asyncio.create_task(owner())
    await ready.wait()

    cl.user_session.set("mcp_close", close)
    cl.user_session.set("mcp_task", task)
    cl.user_session.set("mcp_status", result["status"])
    cl.user_session.set("tool_routes", result["tool_routes"])
    cl.user_session.set("all_tools", result["all_tools"])
    return result["status"]


async def ensure_log_mcps() -> str:
    """Connect the log MCPs for this session if they aren't already, returning a
    status line. Idempotent: a no-op once `setup_log_mcps` has run (it sets
    `mcp_task`). New chats connect eagerly via on_chat_start; resumed threads have
    an empty session, so the first message connects here (lazy)."""
    if cl.user_session.get("mcp_task") is not None:
        return cl.user_session.get("mcp_status") or "Log MCP: connected."
    return await setup_log_mcps()


def mcp_tools_for_model(mcp_tools: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or f"Log MCP tool: {tool.name}",
                "parameters": tool.inputSchema,
            },
        }
        for tool in mcp_tools
    ]


def format_mcp_result(result: Any) -> str:
    parts = []
    for item in result.content:
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
        else:
            parts.append(str(item))
    return "\n".join(parts) if parts else str(result)


def log_usage(provider: "Provider", response: Any, elapsed: float) -> None:
    """Print the provider's raw, per-call usage + our measured wall time to the
    server terminal (gated by STATS_DEBUG). Lets you confirm the footer is just
    the faithful sum of these per-call numbers, and cross-check `in`/`out`
    against the provider's own dashboard. `tok/s` here is end-to-end (includes
    network + time-to-first-token), so it reads lower than the provider's
    internal generation speed."""
    usage = getattr(response, "usage", None)
    if usage is None:
        print(f"[stats] {provider.name} model={provider.model()} "
              f"elapsed={elapsed:.2f}s usage=NONE (backend reported no usage)")
        return
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = (getattr(details, "reasoning_tokens", 0) or 0) if details else 0
    tps = (completion / elapsed) if elapsed > 0 else 0.0
    print(f"[stats] {provider.name} model={provider.model()} "
          f"prompt={prompt} completion={completion} reasoning={reasoning} "
          f"elapsed={elapsed:.2f}s {tps:.1f} tok/s | raw usage: {usage}")


async def create_completion(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> tuple[Any, Provider, float]:
    """Make one chat-completion call, failing over across providers on a 429.
    Each rate-limited provider is benched (see cooldown_for) and the next
    eligible provider is tried. `messages` is preserved, so failover mid
    tool-loop keeps all progress so far. Raises AllProvidersBusy when every
    configured provider is currently benched. Returns (response, provider,
    elapsed_seconds), where elapsed is the LLM generation wall time only; failed
    429 attempts raise before the return, so their latency is never counted."""
    while True:
        provider = select_provider()
        if provider is None:
            now = time.monotonic()
            deadlines = [p.cooled_until for p in configured_providers()]
            wait = (min(deadlines) - now) if deadlines else 0.0
            raise AllProvidersBusy(max(wait, 0.0))
        try:
            started = time.monotonic()
            response = await provider.client().chat.completions.create(
                model=provider.model(),
                messages=messages,
                tools=tools or None,
            )
            elapsed = time.monotonic() - started
            if env("STATS_DEBUG"):
                log_usage(provider, response, elapsed)
            return response, provider, elapsed
        except RateLimitError as exc:
            provider.bench(cooldown_for(exc))


async def run_chat_completion(
    history: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_routes: dict[str, ClientSession],
) -> tuple[str, str, TurnStats]:
    messages = list(history)
    last_provider = "unknown"
    stats = TurnStats()

    for _ in range(MAX_TOOL_ROUNDS):
        response, provider, elapsed = await create_completion(messages, tools)
        last_provider = provider.name
        stats.record(response, elapsed)
        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls or []

        if not tool_calls:
            return assistant_message.content or "", last_provider, stats

        if not tool_routes:
            return assistant_message.content or "MCP tools are not connected.", last_provider, stats

        if assistant_message.content:
            async with cl.Step(name="reasoning", type="llm") as step:
                step.output = assistant_message.content

        messages.append(assistant_message.model_dump(exclude_none=True))
        for tool_call in tool_calls:
            name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments or "{}")
            session = tool_routes.get(name)
            async with cl.Step(name=name, type="tool") as step:
                step.input = json.dumps(arguments, indent=2, default=str)
                if session is None:
                    content = f"Tool `{name}` is not registered with any connected MCP."
                    step.is_error = True
                else:
                    result = await session.call_tool(name, arguments)
                    content = format_mcp_result(result)
                step.output = content
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": content,
                }
            )

    return "I reached the maximum number of tool calls for this request.", last_provider, stats


async def complete(
    history: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_routes: dict[str, ClientSession],
) -> tuple[str, str, TurnStats]:
    if not configured_providers():
        raise RuntimeError("No LLM provider API keys are configured.")
    return await run_chat_completion(history, tools, tool_routes)


def format_footer(provider: str, stats: TurnStats) -> str:
    """One-line italic footer under each answer. When usage is reported:
      _Gemini A · in 12,431 · reasoning 512 · out 1,083 tok · 47 tok/s_
    'out' is completion - reasoning (disjoint buckets); the reasoning segment is
    omitted when zero/absent. Throughput is total completion tokens over LLM
    generation time. Falls back to the provider name when no usage is available."""
    if not stats.has_usage:
        return f"_Provider: {provider}_"

    parts = [provider, f"in {stats.final_prompt_tokens:,}"]
    if stats.total_reasoning_tokens > 0:
        parts.append(f"reasoning {stats.total_reasoning_tokens:,}")
    out_tokens = stats.total_completion_tokens - stats.total_reasoning_tokens
    parts.append(f"out {out_tokens:,} tok")
    if stats.elapsed_seconds > 0:
        parts.append(f"{stats.total_completion_tokens / stats.elapsed_seconds:.0f} tok/s")
    return "_" + " · ".join(parts) + "_"


def strip_footer(text: str) -> str:
    """Drop the trailing stats footer line (e.g. `_Gemini A · in … tok/s_`) that
    on_message appends, so restored history doesn't teach the model to emit it."""
    lines = text.rstrip().split("\n")
    last = lines[-1] if lines else ""
    if last.startswith("_") and last.endswith("_") and ("tok" in last or "Provider:" in last):
        lines = lines[:-1]
        while lines and not lines[-1].strip():
            lines.pop()
    return "\n".join(lines).strip()


def rebuild_history(thread: ThreadDict) -> list[dict[str, Any]]:
    """Reconstruct the LLM message history from a resumed thread's persisted
    steps: system prompt + each user prompt and assistant final answer in order.
    Tool/reasoning steps are display-only and skipped; the stats footer is
    stripped from answers; leading assistant steps before the first user message
    (the on_chat_start greeting) are dropped."""
    history: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT.strip()}]
    seen_user = False
    for step in thread.get("steps") or []:
        content = (step.get("output") or "").strip()
        if not content:
            continue
        if step.get("type") == "user_message":
            seen_user = True
            history.append({"role": "user", "content": content})
        elif step.get("type") == "assistant_message" and seen_user:
            history.append({"role": "assistant", "content": strip_footer(content)})
    return history


@cl.on_chat_resume
async def on_chat_resume(thread: ThreadDict) -> None:
    """Re-enable the composer on a refreshed/reopened thread by rehydrating the
    server-side session. Without this hook Chainlit leaves a resumed thread
    read-only. History is rebuilt from persisted steps here; the log MCP tools
    reconnect lazily on the first message (see on_message)."""
    cl.user_session.set("history", rebuild_history(thread))


@cl.on_chat_start
async def on_chat_start() -> None:
    cl.user_session.set("history", [{"role": "system", "content": SYSTEM_PROMPT.strip()}])
    log_status = await ensure_log_mcps()
    await cl.Message(
        content=(
            "Prototype agent is ready.\n\n"
            f"{get_provider_status()}\n\n"
            f"{log_status}"
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    history = cl.user_session.get("history") or [
        {"role": "system", "content": SYSTEM_PROMPT.strip()}
    ]
    history.append({"role": "user", "content": message.content})

    if not configured_providers():
        await cl.Message(
            content=(
                "I received your message, but no provider API key is configured yet. "
                "Create `.env` from `.env.example`, add at least `GEMINI_API_KEY`, "
                "and restart Chainlit."
            )
        ).send()
        cl.user_session.set("history", history)
        return

    # On a resumed thread the session is fresh and the MCPs aren't connected yet
    # (mcp_task unset). Connect them now, on the first message, with a visible step.
    if cl.user_session.get("mcp_task") is None:
        async with cl.Step(name="reconnecting log tools", type="tool") as step:
            step.output = await ensure_log_mcps()

    tool_routes = cl.user_session.get("tool_routes") or {}
    all_tools = cl.user_session.get("all_tools") or []
    tools = mcp_tools_for_model(all_tools)

    try:
        answer, provider, stats = await complete(history, tools, tool_routes)
    except AllProvidersBusy as exc:
        await cl.Message(content=str(exc)).send()
        cl.user_session.set("history", history)
        return
    except Exception as exc:
        await cl.Message(
            content=(
                "The LLM request failed across all providers. "
                f"Last error: `{type(exc).__name__}: {exc}`"
            )
        ).send()
        cl.user_session.set("history", history)
        return

    answer = answer.strip()
    history.append({"role": "assistant", "content": answer})
    cl.user_session.set("history", history)

    await cl.Message(content=f"{answer}\n\n{format_footer(provider, stats)}").send()


@cl.on_chat_end
async def on_chat_end() -> None:
    close = cl.user_session.get("mcp_close")
    task = cl.user_session.get("mcp_task")
    if close is not None:
        close.set()
    if task is not None:
        try:
            await task
        except Exception as exc:
            print(f"MCP teardown error: {type(exc).__name__}: {exc}")
