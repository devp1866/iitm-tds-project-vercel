"""Phase 4 tests for 7-locale i18n parity, localized chart types, and RTL/bidi HTML export."""

import json
import os
import shutil
import subprocess

import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
I18N_JS = os.path.join(ROOT_DIR, "static", "js", "i18n.js")
EXPORT_JS = os.path.join(ROOT_DIR, "static", "js", "export.js")
HAS_NODE = shutil.which("node") is not None


@pytest.mark.skipif(not HAS_NODE, reason="node runtime not available")
def test_all_7_locales_have_100_percent_key_parity():
    script = f"""
const fs = require('fs');
const vm = require('vm');
const src = fs.readFileSync({json.dumps(I18N_JS)}, 'utf8');
const m = src.match(/const TRANSLATIONS = (\\{{[\\s\\S]*?\\n  \\}});/);
if (!m) throw new Error('TRANSLATIONS missing');
const T = vm.runInNewContext('(' + m[1] + ')');
const locales = Object.keys(T);
const base = Object.keys(T.en);
const diffs = {{}};
for (const l of locales) {{
  const ks = new Set(Object.keys(T[l]));
  const miss = base.filter(k => !ks.has(k));
  const extra = Object.keys(T[l]).filter(k => !base.includes(k));
  if (miss.length || extra.length) diffs[l] = {{ miss, extra }};
}}
process.stdout.write(JSON.stringify({{ locales, count: base.length, diffs, hasChartBar: Boolean(T.ar.chart_type_bar) }}));
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    data = json.loads(proc.stdout)
    assert set(data["locales"]) == {"en", "es", "hi", "fr", "de", "pt", "ar"}
    assert data["diffs"] == {}
    assert data["count"] >= 260
    assert data["hasChartBar"] is True


@pytest.mark.skipif(not HAS_NODE, reason="node runtime not available")
def test_standalone_html_includes_bidi_isolation_fonts_and_unverified_callout():
    script = f"""
const fs = require('fs');
const vm = require('vm');
const ctx = {{
  console,
  lastBlob: null,
  setTimeout: () => 0,
  URL: {{ createObjectURL: b => {{ ctx.lastBlob = b; return 'blob:mock'; }}, revokeObjectURL: () => {{}} }},
  Blob: class MockBlob {{ constructor(parts) {{ this.text = parts.join(''); }} }},
  document: {{
    documentElement: {{ lang: 'hi', dir: 'ltr' }},
    body: {{ appendChild: () => {{}} }},
    createElement: () => ({{ href: '', download: '', click: () => {{}}, remove: () => {{}} }}),
  }},
  window: {{ AUTOLYSIS_CONFIG: {{ geminiModel: 'gemini-test' }} }},
  performance: {{ now: () => 0 }},
}};
ctx.window.window = ctx.window;
vm.runInNewContext(fs.readFileSync({json.dumps(EXPORT_JS)}, 'utf8'), ctx, {{ filename: 'export.js' }});
const payload = {json.dumps({
    "results": {
        "filename": "बिक्री.csv",
        "readme": "## Summary\n\n> Unverified — check Stats tab: mismatch",
        "column_info": {
            "बिक्री": {"dtype": "float64", "n_unique": 3, "n_missing": 0, "pct_missing": 0, "is_numeric": True, "mean": 100, "std": 10, "median": 100}
        },
        "charts": [],
    }
})};
ctx.payload = payload;
vm.runInNewContext('window.ExportModule.exportStandaloneHtml(payload);', ctx);
process.stdout.write(JSON.stringify(ctx.lastBlob.text));
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    html = json.loads(proc.stdout)
    assert "Noto+Sans+Arabic" in html
    assert "Noto+Sans+Devanagari" in html
    assert '<bdi dir="ltr">' in html
    assert 'class="callout-unverified"' in html
    assert 'lang="hi"' in html
