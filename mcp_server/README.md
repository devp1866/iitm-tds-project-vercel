# `autolysis-mcp` — Read-Only Local Stdio MCP Server (MIT)

Zero-network, zero-raw-row-leakage **Model Context Protocol (MCP)** stdio server wrapping three deterministic Autolysis utilities for **Claude Desktop**, **Cursor**, and local coding agents:

1. **`preflight_messy_file(path)`** — Scans a local `.csv`, `.tsv`, or `.xlsx` file inside `AUTOLYSIS_MCP_ALLOWED_DIR` and returns bounded messiness issues (title rows, merged headers, footer totals, mixed currencies, European decimals, FY/Hijri notes) with **0 raw rows echoed**.
2. **`verify_narrative_numbers(markdown, stats_json)`** — Checks numeric claims in AI-generated text against deterministic summary stats (`services/numeric_verifier.py`).
3. **`generate_duckdb_cleaning_sql(schema_json, recipe_json)`** — Emits a reproducible, quoted DuckDB SQL cleaning `SELECT` query (no DDL/DML, 0 LLM tokens).

Need visual Plotly charts, executive `.pptx`/PDF slide decks, Arabic RTL exports, or signed `/receipt/<token>` badges? Open the full web app at **[autolysis.onrender.com](https://autolysis.onrender.com/)**.

## Zero-Dependency Runtime
`server.py` implements MCP stdio JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`) using the Python standard library and existing Autolysis `services/` — **no extra packages are added to Render `requirements.txt`**.

## Claude Desktop / Cursor Config
```json
{
  "mcpServers": {
    "autolysis": {
      "command": "python",
      "args": ["/path/to/repo/mcp_server/server.py"],
      "env": {
        "AUTOLYSIS_MCP_ALLOWED_DIR": "/path/to/your/datasets"
      }
    }
  }
}
```

## Security Invariants
- Strictly local stdio only — **0 outbound network calls**.
- Strict path traversal guard: `preflight_messy_file` rejects symlinks/paths outside `AUTOLYSIS_MCP_ALLOWED_DIR` (defaults to current working directory).
- Never prints raw dataset rows or reads `.env` files.
