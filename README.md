# Dumb SOC Analyst Agent

A small [Chainlit](https://chainlit.io/) prototype of a DFIR-focused AI assistant
that reasons over log data via **two MCP servers running in parallel**:

- **OpenObserve** — [`openobserve-community-mcp`](https://github.com/alilxxey/openobserve-community-mcp),
  a community Python MCP that wraps the OpenObserve OSS REST API. We use this
  because OpenObserve's built-in `/api/{org}/mcp` endpoint is enterprise-only
  and returns `{"error":"MCP server is only available in enterprise edition"}`
  on the OSS build.
- **BigQuery** — Google's official
  [`mcp-toolbox` for databases](https://github.com/googleapis/mcp-toolbox)
  in `--prebuilt bigquery --stdio` mode.

The agent itself isn't tied to any particular log source: Zeek, syslog,
application logs — anything you can push into OpenObserve or load into
BigQuery. Tool calls from the model are routed to whichever MCP server exposed
that tool.

Models: Gemini A/B primary, then Groq and OpenRouter as fallbacks (all via
OpenAI-compatible APIs).

## How it works

- `main.py` is a Chainlit app.
- On chat start it connects to **every MCP server listed in `mcp.json`**. Each
  one that succeeds has its tools unioned into a single list advertised to the
  model. A `tool_name → session` map routes each tool call to the right MCP.
- Each user turn calls `chat.completions.create` against an OpenAI-compatible
  endpoint, up to `MAX_TOOL_ROUNDS = 100` tool rounds per turn. Providers fail
  over on rate limits — Gemini A → Gemini B → Groq → OpenRouter, always
  preferring the highest one whose cooldown has elapsed. The reply is tagged
  with the provider that produced it, plus token and throughput stats.

## Requirements

- `uv.exe` (Python toolchain manager) — also used to launch the OpenObserve MCP.
- Python 3.13, managed by `uv`.
- An OpenObserve OSS instance reachable from this machine (URL + credentials).
- Application Default Credentials for GCP (`gcloud auth application-default login`)
  or a service-account JSON for the BigQuery MCP.

## Setup

```powershell
uv.exe sync
Copy-Item .env.example .env
```

Fill in `.env` with API keys and credentials only:

```env
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-3-pro-preview

GROQ_API_KEY=...
GROQ_MODEL=openai/gpt-oss-120b

# OpenObserve OSS credentials (the server URL lives in mcp.json)
OO_USERNAME=you@example.com
OO_PASSWORD=...

# BigQuery: only if not using gcloud ADC (the project lives in mcp.json)
GOOGLE_APPLICATION_CREDENTIALS=
```

Non-secret connection details — the OpenObserve URL, BigQuery project, etc. —
live in `mcp.json` (see [`mcp.json`](#mcpjson--the-mcp-server-config) below).

The BigQuery MCP binary (`toolbox.exe` on Windows, `toolbox` elsewhere) is
**auto-downloaded** on first run into `./toolbox/` from
`storage.googleapis.com/mcp-toolbox-for-databases`. The `toolbox/` directory
is gitignored.

### `mcp.json` — the MCP server config

`mcp.json` at the repo root is the **single source of truth** for which MCP
servers the app connects to. On each new chat the app reads it and connects to
every server listed — so adding, removing, or reconfiguring a server is just a
config edit, no code changes.

- **Secrets stay out of the file.** Write `${OO_PASSWORD}` and the real value is
  pulled from `.env` at connect time. Anything non-secret (URLs, project IDs)
  can be written literally.
- **Convenience commands.** `command: "uvx"` resolves to the `uvx` on your PATH;
  `command: "toolbox"` auto-downloads the BigQuery binary into `./toolbox/`.
  Any other command runs as-is.
- **Two files.** `mcp.json` is **gitignored** (it holds your real internal URLs);
  the committed **`mcp.json.example`** is the template. On first run the app
  seeds `mcp.json` from the example if it's missing. When you add a server, add
  it to **both** files. The same `mcp.json` also works in other MCP-aware tools
  (Claude Desktop, Cursor, VS Code).

Template (`mcp.json.example`):

```json
{
  "mcpServers": {
    "openobserve": {
      "command": "uvx",
      "args": ["--from", "openobserve-community-mcp", "openobserve-mcp"],
      "env": {
        "OO_BASE_URL": "https://your-openobserve-host.example.com",
        "OO_ORG_ID": "default",
        "OO_AUTH_MODE": "basic",
        "OO_USERNAME": "${OO_USERNAME}",
        "OO_PASSWORD": "${OO_PASSWORD}"
      }
    },
    "bigquery": {
      "command": "toolbox",
      "args": ["--prebuilt", "bigquery", "--stdio"],
      "env": {
        "BIGQUERY_PROJECT": "your-gcp-project-id",
        "BIGQUERY_LOCATION": "US",
        "GOOGLE_APPLICATION_CREDENTIALS": "${GOOGLE_APPLICATION_CREDENTIALS}"
      }
    }
  }
}
```

## Run

```powershell
uv.exe run chainlit run main.py -w
```

Chainlit prints the local URL, usually `http://localhost:8000`. The welcome
message reports whether each provider key is configured and which MCP servers
came up, with tool counts and the error for any that failed.

## BigQuery: loading logs

If you want sample data in BigQuery,
`upload_zeek_cleaned_to_bigquery.ps1` ships the contents of `zeek_cleaned/`
into the dataset the agent queries:

```powershell
.\upload_zeek_cleaned_to_bigquery.ps1
.\upload_zeek_cleaned_to_bigquery.ps1 -ZeekCleanedDir zeek_cleaned -Location US
```

What it does:

- Uses the active `gcloud` project (`gcloud config get-value project`).
- Creates dataset `zeek_logs_20260524` in the chosen location if it doesn't
  exist.
- Walks `zeek_cleaned/<pcap>/<run>/*.log`, skipping `ldap.log`,
  `ldap_search.log`, `weird.log`, and `packet_filter.log`.
- Groups files by log name, stamps each record with `source_pcap`, and
  `bq load`s the combined NDJSON into one table per log type with schema
  autodetect and `ALLOW_FIELD_ADDITION`.

The script is Zeek-specific because that's the sample data shipped here. The
agent itself doesn't care what kind of logs you load.

## Project layout

```
main.py                              # Chainlit app + provider failover + multi-MCP wiring
chainlit.md                          # Chainlit welcome screen
pyproject.toml / uv.lock             # uv-managed dependencies
.env.example                         # API keys + credentials template
mcp.json.example                     # MCP server config template (committed)
mcp.json                             # Real MCP server config (gitignored)
.pre-commit-config.yaml              # Secret-scanning pre-commit hooks
toolbox/                             # Auto-downloaded BigQuery MCP binary (gitignored)
upload_zeek_cleaned_to_bigquery.ps1  # Loads zeek_cleaned/ into BigQuery
zeek/                                # Raw Zeek logs from pcap replays (sample data, gitignored)
zeek_cleaned/                        # Sanitised Zeek logs, source for the upload script (gitignored)
```
