"""Phase 3 tests for standalone MIT autolysis-mcp stdio JSON-RPC server."""

from __future__ import annotations

import json

from mcp_server import server as mcp_srv


def test_mcp_initialize_and_tools_list():
    init = mcp_srv.handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["serverInfo"]["name"] == "autolysis-mcp"
    assert mcp_srv.handle_jsonrpc_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    tools_resp = mcp_srv.handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert names == {
        "preflight_messy_file",
        "verify_narrative_numbers",
        "generate_duckdb_cleaning_sql",
    }


def test_mcp_preflight_blocks_traversal_and_hides_raw_rows(monkeypatch, tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv("AUTOLYSIS_MCP_ALLOWED_DIR", str(allowed))

    secret = tmp_path / "secret.csv"
    secret.write_text("ssn,val\n000-00-0000,1\n", encoding="utf-8")

    bad = mcp_srv.handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "preflight_messy_file", "arguments": {"path": "../secret.csv"}},
    })
    assert bad["result"]["isError"] is True
    assert "Access denied" in bad["result"]["content"][0]["text"]

    messy = allowed / "retail_india.csv"
    messy.write_text(
        "Banner Export Row\n\nfiscal_year,city,amount\nFY2025-26,CANARY_CITY_SECRET,1200\nFY2025-26,Delhi,1500\n",
        encoding="utf-8",
    )
    ok = mcp_srv.handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {"name": "preflight_messy_file", "arguments": {"path": "retail_india.csv"}},
    })
    assert ok["result"]["isError"] is False
    text = ok["result"]["content"][0]["text"]
    assert "CANARY_CITY_SECRET" not in text
    parsed = json.loads(text)
    assert parsed["raw_rows_returned"] == 0
    assert parsed["skip_rows_recommended"] == 2
    assert any(i["id"] == "indian_fiscal_year" for i in parsed["issues"])


def test_mcp_verify_and_cleaning_sql():
    v = mcp_srv.handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "verify_narrative_numbers",
            "arguments": {
                "markdown": "Average revenue [revenue: mean=100, n=10, nulls=0]",
                "stats_json": {"shape": {"rows": 10}, "numeric_aggregates": {"revenue": {"mean": 100.0, "count": 10, "null_count": 0}}},
            },
        },
    })
    assert v["result"]["isError"] is False
    vp = json.loads(v["result"]["content"][0]["text"])
    assert vp["checked_count"] >= 1

    sql_res = mcp_srv.handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "tools/call",
        "params": {
            "name": "generate_duckdb_cleaning_sql",
            "arguments": {
                "schema_json": {
                    "table": "orders; DROP TABLE x",
                    "columns": [{"name": "city", "type": "VARCHAR"}, {"name": "mrr", "type": "DOUBLE"}],
                },
                "recipe_json": {"trim_whitespace": True, "dedupe_rows": True, "impute_numeric_median": True},
            },
        },
    })
    assert sql_res["result"]["isError"] is False
    sp = json.loads(sql_res["result"]["content"][0]["text"])
    assert sp["read_only"] is True
    assert sp["llm_tokens_used"] == 0
    assert "SELECT DISTINCT" in sp["sql"]
    assert "COALESCE(\"mrr\", MEDIAN(\"mrr\") OVER ())" in sp["sql"]
    assert "TRIM(CAST(\"city\" AS VARCHAR))" in sp["sql"]
