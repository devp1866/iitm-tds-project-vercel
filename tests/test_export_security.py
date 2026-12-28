"""Phase 2 security, XSS escaping, CSV formula neutralization, and client/server parity tests."""

import json
import os
import shutil
import subprocess

import pytest

from app import app
from services.analysis import _neutralize_csv_cell
from services.cleaning import parse_cleaning_recipe

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORT_JS = os.path.join(ROOT_DIR, "static", "js", "export.js")
AUTH_JS = os.path.join(ROOT_DIR, "static", "js", "auth.js")
STYLE_CSS = os.path.join(ROOT_DIR, "static", "css", "style.css")

HAS_NODE = shutil.which("node") is not None


def _run_export_js(expr: str):
    """Execute a small JS snippet with static/js/export.js loaded in a minimal mock browser."""
    harness = f"""
const fs = require('fs');
const vm = require('vm');
const ctx = {{
  console,
  lastBlob: null,
  setTimeout: () => 0,
  URL: {{ createObjectURL: b => {{ ctx.lastBlob = b; return 'blob:mock'; }}, revokeObjectURL: () => {{}} }},
  Blob: class MockBlob {{ constructor(parts, opts) {{ this.text = parts.join(''); this.type = opts?.type || ''; }} }},
  document: {{
    documentElement: {{ lang: 'en', dir: 'ltr' }},
    body: {{ appendChild: () => {{}} }},
    createElement: () => ({{ href: '', download: '', click: () => {{}}, remove: () => {{}} }}),
  }},
  window: {{ AUTOLYSIS_CONFIG: {{ geminiModel: 'gemini-test-model' }} }},
  performance: {{ now: () => 0 }},
}};
ctx.window.window = ctx.window;
vm.runInNewContext(fs.readFileSync({json.dumps(EXPORT_JS)}, 'utf8'), ctx, {{ filename: 'export.js' }});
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
def test_safe_json_for_script_blocks_script_breakouts():
    """safeJsonForScript neutralizes </script>, angle brackets, &, and Unicode line separators."""
    payload = {
        "title": "</script><script>alert(1)</script>&test\u2028\u2029",
        "nested": ["<b>x</b>", "</SCRIPT>"],
    }
    encoded = _run_export_js(f"return window.ExportModule.safeJsonForScript({json.dumps(payload)});")
    assert "</script>" not in encoded.lower()
    assert "<" not in encoded
    assert ">" not in encoded
    assert "&" not in encoded
    assert "\u2028" not in encoded
    assert "\u2029" not in encoded
    assert json.loads(encoded) == payload

    undef_encoded = _run_export_js("return window.ExportModule.safeJsonForScript(undefined);")
    assert undef_encoded == "null"


@pytest.mark.skipif(not HAS_NODE, reason="node runtime not available")
def test_sanitize_csv_cell_matches_server_neutralization():
    """Client sanitizeCsvCell matches services.analysis._neutralize_csv_cell on formula payloads."""
    cases = [
        "=1+1",
        "+CMD|' /C calc'!A0",
        "-2+3",
        "@SUM(A1:A2)",
        "\t=1+1",
        "\r=1+1",
        " =1+1",
        "   @SUM(A1)",
        "normal text",
        "",
    ]
    js_out = _run_export_js(
        f"return {json.dumps(cases)}.map(v => window.ExportModule.sanitizeCsvCell(v));"
    )
    for raw, client_val in zip(cases, js_out):
        assert client_val == _neutralize_csv_cell(raw), f"Mismatch for {raw!r}"

    # Finite numbers and booleans pass through cleanly without apostrophe prefixes
    typed = _run_export_js(
        "return [window.ExportModule.sanitizeCsvCell(-42.5), window.ExportModule.sanitizeCsvCell(true), window.ExportModule.sanitizeCsvCell(null)];"
    )
    assert typed == ["-42.5", "true", ""]


@pytest.mark.skipif(not HAS_NODE, reason="node runtime not available")
def test_validate_cleaning_recipe_matches_server_contract():
    """Client validateCleaningRecipe enforces same bounds/types and ignores unknown keys."""
    valid_raw = json.dumps({"drop_high_null_cols": False, "null_threshold": 0.5, "unknown_key": "ignored"})
    client_ok = _run_export_js(f"return window.ExportModule.validateCleaningRecipe({json.dumps(valid_raw)});")
    assert client_ok["valid"] is True
    assert client_ok["recipe"] == parse_cleaning_recipe(valid_raw)

    invalid_inputs = [
        "{bad json",
        "[]",
        '"string"',
        json.dumps({"dedupe_rows": "true"}),
        json.dumps({"null_threshold": 0.05}),
        json.dumps({"null_threshold": 1.2}),
        json.dumps({"null_threshold": True}),
        "x" * 9000,
    ]
    for raw in invalid_inputs:
        res = _run_export_js(f"return window.ExportModule.validateCleaningRecipe({json.dumps(raw)});")
        assert res["valid"] is False, f"Expected invalid for {raw[:40]!r}"
        with pytest.raises(ValueError):
            parse_cleaning_recipe(raw)


@pytest.mark.skipif(not HAS_NODE, reason="node runtime not available")
def test_apply_cleaning_preview_runs_all_6_rules_without_mutation():
    """applyCleaningPreview runs all 6 rules accurately, handles empty input, and preserves input."""
    rows = [
        {" mostly_null ": "x", "val": " 10 ", "dt": "2026-01-05", "empty_col": None},
        {" mostly_null ": "y", "val": "20", "dt": "2026-01-06", "empty_col": None},
        {" mostly_null ": "y", "val": "20", "dt": "2026-01-06", "empty_col": None},
        {" mostly_null ": "z", "val": "", "dt": "2026-01-07", "empty_col": None},
        {" mostly_null ": "w", "val": "30", "dt": "2026-01-08", "empty_col": None},
    ]
    fields = [" mostly_null ", "val", "dt", "empty_col"]
    out = _run_export_js(
        f"""
        const rows = {json.dumps(rows)};
        const snapshot = JSON.stringify(rows);
        const res = window.ExportModule.applyCleaningPreview(rows, {json.dumps(fields)}, null);
        const empty = window.ExportModule.applyCleaningPreview([], [], null);
        return {{ res, mutated: JSON.stringify(rows) !== snapshot, emptyRows: empty.rowsAfter }};
        """
    )
    assert out["mutated"] is False
    assert out["emptyRows"] == 0
    res = out["res"]
    assert "empty_col" in res["droppedColumns"]
    assert "empty_col" not in res["cleanedFields"]
    assert res["duplicatesRemoved"] == 1
    assert "val" in res["imputedColumns"]
    assert res["rowsBefore"] == 5 and res["rowsAfter"] == 4
    assert len(res["perRule"]) == 6


@pytest.mark.skipif(not HAS_NODE, reason="node runtime not available")
def test_standalone_html_escapes_xss_and_sets_rtl_dir():
    """exportStandaloneHtml escapes XSS vectors in filename, markdown, columns, and chart JSON."""
    xss = "</script><img src=x onerror=alert(1)>"
    html = _run_export_js(
        f"""
        document.documentElement.lang = 'ar';
        document.documentElement.dir = 'rtl';
        window.ExportModule.exportStandaloneHtml({{
          results: {{
            filename: {json.dumps(xss + ".csv")},
            readme: {json.dumps("# Title " + xss + "\\n\\n" + "<script>alert(2)</script>")},
            column_info: {{ {json.dumps(xss)}: {{ dtype: "text", n_unique: 1, n_missing: 0, pct_missing: 0, top_values: {{ "a": 1 }} }} }},
            charts: [{{ title: {json.dumps(xss)}, figure: {{ data: [{{ x: [{json.dumps(xss)}], y: [1], type: "bar" }}], layout: {{}} }} }}],
            cleaning_report: {{ rows_before: 2, rows_after: 2, cols_before: 1, cols_after: 1, recipe: {{ dedupe_rows: true }}, rule_results: [] }},
          }},
        }});
        return lastBlob.text;
        """
    )
    assert 'lang="ar" dir="rtl"' in html
    assert "<script>alert(2)</script>" not in html
    assert "<img src=x onerror=alert(1)>" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "\\u003c/script\\u003e" in html
    assert 'id="autolysis-chart-data"' in html


def test_phase2_templates_csp_and_cleanup_invariants():
    """Verify jsPDF 4.2.1 SRI, no html2pdf, no #pdf-light-clone, no signInWithPopup, and Phase 2 hooks."""
    html = app.test_client().get("/").get_data(as_text=True)
    assert "html2pdf" not in html
    assert "cdnjs.cloudflare.com/ajax/libs/jspdf/4.2.1/jspdf.umd.min.js" in html
    assert "sha512-plOdviVmws4Y3JAvbnpfKb2hVxKM1lCwsi3vmElYRj+tiDLffZ4FVUj5a8vyKJ9pIgl8JCAHEJ4D1iUKBecswg==" in html
    assert "js/export.js" in html
    assert 'id="auth-google-btn"' in html
    assert 'id="export-menu-btn"' in html
    assert 'id="download-pdf-btn"' in html
    assert 'id="download-cleaned-btn"' in html
    assert 'id="cleaning-checklist-panel"' in html

    with open(STYLE_CSS, encoding="utf-8") as f:
        css = f.read()
    assert "#pdf-light-clone" not in css

    with open(AUTH_JS, encoding="utf-8") as f:
        auth_js = f.read()
    assert "signInWithRedirect" in auth_js
    assert "getRedirectResult" in auth_js
    assert "signInWithPopup" not in auth_js
