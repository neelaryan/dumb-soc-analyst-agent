# Dumb SOC Analyst Agent

Prototype Chainlit app for a simple DFIR-focused AI agent.

Add your Gemini and Groq API keys to `.env`, restart the app, and ask about an investigation workflow, artifact, log query, or analysis step.

The app connects to whatever MCP servers are listed in `mcp.json` and unions their tools. Out of the box that's:

- **OpenObserve** (community MCP, `uvx openobserve-community-mcp`) — wraps the OpenObserve OSS REST API since the built-in `/mcp` endpoint is enterprise-only.
- **BigQuery** (Google's official `mcp-toolbox` binary, `--prebuilt bigquery --stdio`) — purpose-built tools for the configured BigQuery project.

Tool calls are routed to whichever server exposed that tool.
