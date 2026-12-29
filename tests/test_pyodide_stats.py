"""Phase 3 tests for Pyodide Stats Lab client gating, Story Cards, and zero-KB initial load."""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import pytest

from app import app

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYODIDE_CLIENT_JS = os.path.join(ROOT_DIR, "static", "js", "pyodide_stats_client.js")
STORY_CARDS_JS = os.path.join(ROOT_DIR, "static", "js", "story_cards.js")
HAS_NODE = shutil.which("node") is not None


def test_home_loads_zero_pyodide_runtime_on_initial_render():
    html = app.test_client().get("/").get_data(as_text=True)
    assert "statslab-card" in html
    assert "cdn.jsdelivr.net/pyodide" not in html
    # Global CSP stays strict ('wasm-unsafe-eval' only, never broad 'unsafe-eval')
    csp = app.test_client().get("/").headers.get("Content-Security-Policy", "")
    assert "'wasm-unsafe-eval'" in csp
    assert "'unsafe-eval'" not in csp


@pytest.mark.skipif(not HAS_NODE, reason="node runtime not available")
def test_pyodide_stats_client_gates_savedata_and_20mb_cap():
    script = f"""
const fs = require('fs');
const vm = require('vm');
const ctx = {{
  WebAssembly: {{}},
  Worker: function MockWorker() {{}},
  Blob: class B {{ constructor(p) {{ this.size = p.join('').length; }} }},
  navigator: {{ connection: {{ saveData: true, effectiveType: '4g' }}, deviceMemory: 8 }},
  window: {{}},
}};
ctx.window = ctx;
vm.runInNewContext(fs.readFileSync({json.dumps(PYODIDE_CLIENT_JS)}, 'utf8'), ctx);
const blocked = ctx.window.PyodideStatsLab.checkSupport();

ctx.navigator = {{ connection: {{ saveData: false, effectiveType: '4g' }}, deviceMemory: 2 }};
const lowMem = ctx.window.PyodideStatsLab.checkSupport();

let oversizeErr = '';
try {{
  ctx.window.PyodideStatsLab.validateInput({{ size: 21 * 1024 * 1024 }}, 'welch_t', 'a', 'b');
}} catch (e) {{ oversizeErr = e.message; }}

let badTestErr = '';
try {{
  ctx.window.PyodideStatsLab.validateInput({{ size: 100 }}, 'evil_exec', 'a', 'b');
}} catch (e) {{ badTestErr = e.message; }}

process.stdout.write(JSON.stringify({{
  blockedSup: blocked.supported,
  blockedNet: blocked.blockedNetwork,
  lowMemFlag: lowMem.lowMemory,
  lowMemSup: lowMem.supported,
  oversizeErr,
  badTestErr,
  tests: ctx.window.PyodideStatsLab.SUPPORTED_TESTS,
  version: ctx.window.PyodideStatsLab.PYODIDE_VERSION,
}}));
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    data = json.loads(proc.stdout)
    assert data["blockedSup"] is False and data["blockedNet"] is True
    assert data["lowMemFlag"] is True and data["lowMemSup"] is True
    assert "20 MB" in data["oversizeErr"]
    assert "valid statistical test" in data["badTestErr"]
    assert set(data["tests"]) == {"welch_t", "mannwhitney", "chi_square", "anova", "ols"}
    assert data["version"] == "314.0.8"


@pytest.mark.skipif(not HAS_NODE, reason="node runtime not available")
def test_story_cards_builder_generates_five_cards():
    script = f"""
const fs = require('fs');
const vm = require('vm');
const ctx = {{ window: {{}} }};
ctx.window = ctx;
vm.runInNewContext(fs.readFileSync({json.dumps(STORY_CARDS_JS)}, 'utf8'), ctx);
const cards = ctx.window.StoryCards._buildCardsData({{
  filename: 'sales.csv',
  readme: '## Summary\\n- Revenue climbed 18% quarter over quarter across EMEA.',
  anomaly_data: {{ anomaly_count: 3, anomaly_pct: 4.5 }},
  summary_meta: {{
    rows_analyzed: 100,
    top_correlations: [{{ col1: 'seats', col2: 'mrr', correlation: 0.91 }}],
    cleaning_report: {{ rows_before: 105, rows_after: 100, duplicates_removed: 5, actions: ['dedupe'] }},
    zero_raw_rows_sent: true,
    recipe_hash: 'abc123def456',
  }},
}});
process.stdout.write(JSON.stringify(cards));
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    cards = json.loads(proc.stdout)
    assert len(cards) == 5
    assert cards[1]["metric"] == "r = 0.91"
    assert cards[4]["metric"] == "#abc123def456"
