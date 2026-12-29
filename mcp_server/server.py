"""
mcp_server/server.py — Zero-dependency MIT stdio MCP server for Autolysis.

Implements MCP JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`) over
stdin/stdout with strictly local, read-only tools:
  1. preflight_messy_file(path)
  2. verify_narrative_numbers(markdown, stats_json)
  3. generate_duckdb_cleaning_sql(schema_json, recipe_json)

Security invariants:
  - 0 outbound network calls
  - Strict directory allowlist (AUTOLYSIS_MCP_ALLOWED_DIR) blocking path traversal
  - 0 raw rows echoed in tool outputs
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when launched directly via stdio.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

SERVER_INFO = {"name": "autolysis-mcp", "version": "0.1.0"}
PROTOCOL_VERSION = "2024-11-05"
_SAFE_EXTS = {".csv", ".tsv", ".xlsx"}
_MAX_FILE_BYTES = 25 * 1024 * 1024
_SAFE_IDENT_RE = re.compile(r"[^A-Za-z0-9_\u0600-\u06FF\u0900-\u097F ]+")


def _allowed_root() -> Path:
    raw = os.getenv("AUTOLYSIS_MCP_ALLOWED_DIR", "").strip()
    base = Path(raw) if raw else Path.cwd()
    return base.resolve()


def _resolve_safe_path(raw_path: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("path is required.")
    root = _allowed_root()
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("Access denied: path must stay inside AUTOLYSIS_MCP_ALLOWED_DIR.") from exc
    if not resolved.exists() or not resolved.is_file():
        raise ValueError("File does not exist.")
    if resolved.suffix.lower() not in _SAFE_EXTS:
        raise ValueError("Unsupported file extension. Allowed: .csv, .tsv, .xlsx.")
    if resolved.stat().st_size > _MAX_FILE_BYTES:
        raise ValueError("File exceeds 25 MB local MCP limit.")
    return resolved


def _quote_ident(name: str) -> str:
    cleaned = _SAFE_IDENT_RE.sub("_", str(name or "col")).strip() or "col"
    return '"' + cleaned.replace('"', '""') + '"'


def tool_preflight_messy_file(args: dict[str, Any]) -> dict[str, Any]:
    """Inspect a local messy CSV/TSV/XLSX file without returning raw rows."""
    from services.messy_preflight import (
        detect_csv_title_row,
        detect_regional_date_conventions,
        detect_xlsx_messiness,
    )

    path = _resolve_safe_path(args.get("path", ""))
    ext = path.suffix.lower()
    if ext == ".xlsx":
        report = detect_xlsx_messiness(str(path), sheet_name=args.get("sheet_name"))
        issues = report.get("issues", [])
        return {
            "file": path.name,
            "format": "xlsx",
            "issue_count": len(issues),
            "issues": [
                {
                    "id": i.get("id"),
                    "severity": i.get("severity"),
                    "label": i.get("label"),
                    "fix_key": i.get("fix_key"),
                    "columns": i.get("columns", [])[:20],
                }
                for i in issues
            ],
            "raw_rows_returned": 0,
        }

    sep = "\t" if ext == ".tsv" else ","
    skip_rows = detect_csv_title_row(str(path), encoding="utf-8", separator=sep)
    issues: list[dict[str, Any]] = []
    if skip_rows > 0:
        issues.append({
            "id": "title_rows",
            "severity": "warn",
            "label": f"Title/metadata rows detected above header (skip_rows={skip_rows})",
            "fix_key": "skip_title_rows",
            "columns": [],
        })
    # Bounded header + regional date marker inspection only (never echoes row values)
    import csv

    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter=sep)
        for _ in range(skip_rows):
            next(reader, None)
        header = next(reader, []) or []
        sample_rows = [row for _, row in zip(range(50), reader)]
    for note in detect_regional_date_conventions(header, sample_rows):
        issues.append({
            "id": note.get("id"),
            "severity": note.get("severity"),
            "label": note.get("label"),
            "fix_key": note.get("fix_key"),
            "columns": note.get("columns", [])[:20],
        })
    return {
        "file": path.name,
        "format": ext.lstrip("."),
        "skip_rows_recommended": skip_rows,
        "column_count": len(header),
        "issue_count": len(issues),
        "issues": issues,
        "raw_rows_returned": 0,
    }


def tool_verify_narrative_numbers(args: dict[str, Any]) -> dict[str, Any]:
    """Deterministically verify numeric claims in markdown against aggregate stats JSON."""
    from services.numeric_verifier import verify_story_claims

    markdown = str(args.get("markdown") or "")
    if len(markdown) > 50_000:
        raise ValueError("markdown exceeds 50,000 character limit.")
    raw_stats = args.get("stats_json")
    stats = json.loads(raw_stats) if isinstance(raw_stats, str) else raw_stats
    if not isinstance(stats, dict):
        raise ValueError("stats_json must be a JSON object.")
    return verify_story_claims(markdown, stats)


def tool_generate_duckdb_cleaning_sql(args: dict[str, Any]) -> dict[str, Any]:
    """Emit a deterministic, quoted read-only DuckDB SELECT cleaning recipe."""
    raw_schema = args.get("schema_json")
    schema = json.loads(raw_schema) if isinstance(raw_schema, str) else raw_schema
    if not isinstance(schema, dict):
        raise ValueError("schema_json must be a JSON object with 'table' and 'columns'.")
    table_ident = _quote_ident(schema.get("table") or "dataset")
    cols = schema.get("columns")
    if not isinstance(cols, list) or not (1 <= len(cols) <= 200):
        raise ValueError("schema_json.columns must contain 1 to 200 entries.")

    raw_recipe = args.get("recipe_json")
    recipe = json.loads(raw_recipe) if isinstance(raw_recipe, str) else (raw_recipe or {})
    if not isinstance(recipe, dict):
        raise ValueError("recipe_json must be a JSON object.")

    trim_ws = bool(recipe.get("trim_whitespace", True))
    dedupe = bool(recipe.get("dedupe_rows", True))
    impute_med = bool(recipe.get("impute_numeric_median", False))

    select_exprs: list[str] = []
    for entry in cols:
        if not isinstance(entry, dict) or not entry.get("name"):
            raise ValueError("Each column entry requires a 'name'.")
        cname = str(entry["name"])
        ctype = str(entry.get("type") or "VARCHAR").upper()
        q = _quote_ident(cname)
        if any(tok in ctype for tok in ("INT", "FLOAT", "DOUBLE", "DECIMAL", "NUMERIC")):
            if impute_med:
                select_exprs.append(
                    f"COALESCE({q}, MEDIAN({q}) OVER ()) AS {q}"
                )
            else:
                select_exprs.append(q)
        elif trim_ws and any(tok in ctype for tok in ("CHAR", "TEXT", "STRING")):
            select_exprs.append(f"TRIM(CAST({q} AS VARCHAR)) AS {q}")
        else:
            select_exprs.append(q)

    keyword = "SELECT DISTINCT" if dedupe else "SELECT"
    sql = f"{keyword}\n  " + ",\n  ".join(select_exprs) + f"\nFROM {table_ident};"
    return {
        "sql": sql,
        "read_only": True,
        "llm_tokens_used": 0,
        "hosted_reports_url": "https://autolysis.onrender.com/",
    }


TOOLS: list[dict[str, Any]] = [
    {
        "name": "preflight_messy_file",
        "description": "Scan a local CSV, TSV, or XLSX file for 6 classes of spreadsheet messiness (title rows, merged headers, footer totals, mixed currencies, locale decimals, regional dates). Returns metadata only (0 raw rows).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path inside AUTOLYSIS_MCP_ALLOWED_DIR."},
                "sheet_name": {"type": "string", "description": "Optional Excel worksheet name."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "verify_narrative_numbers",
        "description": "Deterministically verify numeric claims in markdown text against pre-computed summary stats JSON.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "markdown": {"type": "string"},
                "stats_json": {"type": ["object", "string"]},
            },
            "required": ["markdown", "stats_json"],
        },
    },
    {
        "name": "generate_duckdb_cleaning_sql",
        "description": "Generate a deterministic, read-only DuckDB SQL cleaning query from column schema and cleaning recipe JSON (0 LLM tokens).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "schema_json": {"type": ["object", "string"]},
                "recipe_json": {"type": ["object", "string"]},
            },
            "required": ["schema_json"],
        },
    },
]

_DISPATCH = {
    "preflight_messy_file": tool_preflight_messy_file,
    "verify_narrative_numbers": tool_verify_narrative_numbers,
    "generate_duckdb_cleaning_sql": tool_generate_duckdb_cleaning_sql,
}


def handle_jsonrpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one MCP JSON-RPC 2.0 request dict; return None for notifications."""
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        fn = _DISPATCH.get(name)
        if not fn:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        try:
            result = fn(args if isinstance(args, dict) else {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    """Run MCP JSON-RPC 2.0 server loop over stdio."""
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        if not isinstance(msg, dict):
            continue
        out = handle_jsonrpc_request(msg)
        if out is not None:
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
