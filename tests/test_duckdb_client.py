"""Phase 3 client DuckDB-WASM guardrails, SQL parity, device fallback, and template checks."""

import json
import os
import shutil
import subprocess

import pytest

from app import app
from services.sql_validator import validate_readonly_sql

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUCKDB_JS = os.path.join(ROOT_DIR, "static", "js", "duckdb_worker_client.js")
JOIN_JS = os.path.join(ROOT_DIR, "static", "js", "join_assistant.js")

HAS_NODE = shutil.which("node") is not None


def _run_duckdb_js(expr: str, env_overrides: str = ""):
    harness = f"""
const fs = require('fs');
const vm = require('vm');
const ctx = {{
  console,
  setTimeout,
  clearTimeout,
  performance: {{ now: () => 0 }},
  WebAssembly: {{ instantiate: () => {{}} }},
  Worker: function MockWorker() {{}},
  navigator: {{ deviceMemory: 8, connection: {{ saveData: false, effectiveType: '4g' }} }},
  window: {{}},
}};
{env_overrides}
ctx.window.window = ctx.window;
vm.runInNewContext(fs.readFileSync({json.dumps(DUCKDB_JS)}, 'utf8'), ctx, {{ filename: 'duckdb_worker_client.js' }});
const result = vm.runInNewContext('(function() {{ ' + {json.dumps(expr)} + ' }})()', ctx);
process.stdout.write(JSON.stringify(result));
"""
    proc = subprocess.run(
        ["node", "-e", harness],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout)


@pytest.mark.skipif(not HAS_NODE, reason="node runtime not available")
def test_client_sql_validator_parity_with_server():
    """Client validateReadonlySql matches server validator on valid and adversarial SQL."""
    cases = [
        'SELECT "region", SUM("mrr_usd") FROM "dataset" GROUP BY 1',
        "WITH cte AS (SELECT 1 AS a) SELECT * FROM cte",
        "SELECT 1; DROP TABLE dataset",
        "SELECT * FROM dataset -- comment",
        "SELECT /* x */ * FROM dataset",
        "COPY dataset TO '/tmp/x.csv'",
        "SELECT * FROM read_csv_auto('https://evil.example/a.csv')",
        "SELECT * FROM 'https://evil.example/a.csv'",
        "PRAGMA database_list",
        "ATTACH 'evil.db' AS e",
        "SELECT http_get('https://evil.example')",
        "SELECT * FROM dataset WHERE note = 'DROP TABLE ok'",
    ]
    js_results = _run_duckdb_js(
        f"return {json.dumps(cases)}.map(q => window.DuckDBClient.validateReadonlySql(q).valid);"
    )
    for sql, client_valid in zip(cases, js_results):
        try:
            validate_readonly_sql(sql)
            server_valid = True
        except ValueError:
            server_valid = False
        assert client_valid == server_valid, f"Parity mismatch for: {sql!r}"


@pytest.mark.skipif(not HAS_NODE, reason="node runtime not available")
def test_check_support_detects_constrained_and_unsupported_devices():
    """Device/bandwidth guardrails flag saveData, 2g/3g, low RAM, and missing WebAssembly."""
    normal = _run_duckdb_js("return window.DuckDBClient.checkSupport();")
    assert normal["supported"] is True
    assert normal["constrained"] is False
    assert normal["wasmVersion"] == "1.32.0"

    low_mem = _run_duckdb_js(
        "return window.DuckDBClient.checkSupport();",
        "ctx.navigator = { deviceMemory: 2, connection: { saveData: true, effectiveType: '3g' } };",
    )
    assert low_mem["supported"] is True
    assert low_mem["constrained"] is True
    assert len(low_mem["reasons"]) == 3

    no_wasm = _run_duckdb_js(
        "return window.DuckDBClient.checkSupport();",
        "ctx.WebAssembly = undefined;",
    )
    assert no_wasm["supported"] is False


def test_duckdb_client_stays_single_threaded_and_lazy():
    """Verify no COI/pthreadWorker bundles and no eager WASM fetch on initial load."""
    with open(DUCKDB_JS, encoding="utf-8") as f:
        src = f.read()
    assert "duckdb-coi" not in src
    assert "pthreadWorker" not in src
    assert "@duckdb/duckdb-wasm@" in src
    assert "await import(ESM_URL)" in src

    html = app.test_client().get("/").get_data(as_text=True)
    assert "duckdb_worker_client.js" in html
    assert "join_assistant.js" in html
    assert "duckdb-eh.wasm" not in html
    assert "duckdb-mvp.wasm" not in html
    assert 'id="open-join-assistant-btn"' in html
    assert 'id="join-assistant-panel"' in html
    assert 'id="chat-wasm-notice"' in html
    assert 'id="agent-mode-toggle"' in html
    assert os.path.exists(JOIN_JS)
