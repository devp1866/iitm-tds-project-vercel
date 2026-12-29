"""Phase 3 CSP header and /chat/sql security boundary tests."""

import json
from unittest.mock import patch

from app import app
from models import db


def test_csp_allows_wasm_unsafe_eval_and_forbids_unsafe_eval():
    """CSP includes 'wasm-unsafe-eval', worker-src blob:, jsDelivr, and forbids 'unsafe-eval'."""
    res = app.test_client().get("/")
    assert res.status_code == 200
    csp = res.headers.get("Content-Security-Policy") or ""
    assert "'wasm-unsafe-eval'" in csp
    assert "'unsafe-eval'" not in csp
    assert "worker-src 'self' blob:" in csp
    assert "https://cdn.jsdelivr.net" in csp
    # Ensure no global COOP/COEP headers break Firebase Auth / CDNs
    assert "Cross-Origin-Opener-Policy" not in res.headers
    assert "Cross-Origin-Embedder-Policy" not in res.headers


def test_chat_sql_returns_validated_sql_with_zero_raw_rows(monkeypatch):
    """POST /chat/sql forwards schema + aggregate stats only and returns validated SQL."""
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    db._mock_store.clear()

    db.create_job("job_sql_1", "saas.csv", "csv", owner_id="local-dev")
    db.save_report(
        "job_sql_1",
        {
            "filename": "saas.csv",
            "readme": "# OK",
            "charts": [],
            "context": {
                "filename": "saas.csv",
                "shape": {"rows": 25, "cols": 2},
                "columns": ["region", "mrr_usd"],
                "dtypes": {"region": "Utf8", "mrr_usd": "Float64"},
                "anomaly_summary": {"top_anomalies": [{"region": "SECRET_CANARY"}]},
            },
            "column_info": {},
            "anomaly_data": {},
        },
        owner_id="local-dev",
    )
    db.update_job_status("job_sql_1", "done", progress=100, progress_label="Done")

    captured = {}

    def fake_gen(context, question, tables_schema=None, previous_sql=None, previous_error=None):
        captured["context"] = context
        captured["question"] = question
        return {
            "sql": 'SELECT "region", SUM("mrr_usd") AS total_mrr FROM "dataset" GROUP BY "region"',
            "explanation": "Sums MRR by region.",
            "suggested_chart": {"type": "bar", "x": "region", "y": "total_mrr"},
        }

    with patch("app.generate_sql_query", side_effect=fake_gen):
        res = app.test_client().post(
            "/chat/sql",
            json={"job_id": "job_sql_1", "question": "sum mrr_usd by region"},
        )
    assert res.status_code == 200
    body = res.get_json()
    assert body["raw_rows_sent"] == 0
    assert body["sql"].startswith('SELECT "region"')
    assert body["suggested_chart"]["type"] == "bar"
    assert res.headers.get("Cache-Control") == "no-store"


def test_chat_sql_rejects_malicious_generated_sql(monkeypatch):
    """POST /chat/sql returns 400 when LLM outputs forbidden SQL."""
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    with patch(
        "app.generate_sql_query",
        return_value={
            "sql": "SELECT 1; DROP TABLE dataset",
            "explanation": "bad",
            "suggested_chart": {"type": "table", "x": None, "y": None},
        },
    ):
        res = app.test_client().post(
            "/chat/sql",
            json={
                "question": "drop everything",
                "tables_schema": [{"name": "dataset", "columns": [{"name": "a", "type": "INTEGER"}]}],
            },
        )
    assert res.status_code == 400
    assert "safety validator" in (res.get_json() or {}).get("error", "").lower()


def test_chat_sql_rejects_invalid_schema_payload(monkeypatch):
    """POST /chat/sql rejects invalid table names or empty payloads."""
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    client = app.test_client()
    assert client.post("/chat/sql", json={"question": "hi"}).status_code == 400
    bad = client.post(
        "/chat/sql",
        json={
            "question": "hi",
            "tables_schema": [{"name": "evil; DROP", "columns": [{"name": "a", "type": "INT"}]}],
        },
    )
    assert bad.status_code == 400


def test_chat_sql_enforces_owner_auth(monkeypatch):
    """POST /chat/sql requires auth when REQUIRE_AUTH=true."""
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    res = app.test_client().post(
        "/chat/sql",
        json={
            "question": "count rows",
            "tables_schema": [{"name": "dataset", "columns": [{"name": "a", "type": "INT"}]}],
        },
    )
    assert res.status_code == 401


def test_generate_sql_query_never_forwards_top_anomalies(monkeypatch):
    """Canary test: generate_sql_query sends 0 raw anomaly rows to Gemini."""
    import types
    from unittest.mock import MagicMock
    import services.llm as llm_svc

    fake_client = MagicMock()
    captured_prompt = {}

    def fake_call(client, model, contents, config, stream=False):
        captured_prompt["text"] = str(contents)
        return types.SimpleNamespace(
            text=json.dumps({
                "sql": 'SELECT COUNT(*) FROM "dataset"',
                "explanation": "Counts rows.",
                "suggested_chart": {"type": "table", "x": None, "y": None},
            })
        )

    monkeypatch.setattr(llm_svc, "_get_client", lambda: fake_client)
    monkeypatch.setattr(llm_svc, "_call_with_retry", fake_call)

    out = llm_svc.generate_sql_query(
        context={
            "filename": "secret.csv",
            "shape": {"rows": 10, "cols": 2},
            "columns": ["user", "amount"],
            "dtypes": {"user": "Utf8", "amount": "Float64"},
            "anomaly_summary": {
                "anomaly_count": 1,
                "top_anomalies": [{"user": "CANARY_RAW_USER_999", "amount": 999999}],
            },
        },
        question="count rows",
    )
    assert "CANARY_RAW_USER_999" not in captured_prompt["text"]
    assert "999999" not in captured_prompt["text"]
    assert out["sql"] == 'SELECT COUNT(*) FROM "dataset"'


def test_all_external_scripts_have_sri_hashes():
    """MED-09: Every external https:// <script> in base.html and report.html must carry integrity=sha..."""
    import os
    import re

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script_re = re.compile(r"<script\b[^>]*src=[\"']https://[^\"']+[\"'][^>]*>", re.IGNORECASE)
    for rel in ("templates/base.html", "templates/report.html"):
        with open(os.path.join(root, rel), encoding="utf-8") as fh:
            html = fh.read()
        tags = script_re.findall(html)
        assert tags, f"Expected external scripts in {rel}"
        for tag in tags:
            assert re.search(r'\bintegrity=["\']sha(384|512)-[A-Za-z0-9+/=]+["\']', tag), f"Missing SRI: {tag}"
            assert 'crossorigin="anonymous"' in tag, f"Missing crossorigin: {tag}"


def test_preview_xlsx_csv_validates_and_converts(monkeypatch, tmp_path):
    """Multi-sheet XLSX join helper endpoint converts one sheet to CSV safely."""
    import io
    import openpyxl

    monkeypatch.setenv("REQUIRE_AUTH", "false")
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Orders"
    ws1.append(["order_id", "amount"])
    ws1.append([1, 250])
    ws2 = wb.create_sheet("Customers")
    ws2.append(["customer_id", "region"])
    ws2.append([99, "APAC"])
    buf = io.BytesIO()
    wb.save(buf)
    raw_xlsx = buf.getvalue()

    client = app.test_client()
    r = client.post(
        "/preview/xlsx/csv",
        data={"file": (io.BytesIO(raw_xlsx), "multi.xlsx"), "sheet_name": "Customers"},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    assert "text/csv" in r.content_type
    assert r.headers.get("Cache-Control") == "no-store"
    text = r.get_data(as_text=True)
    assert "customer_id,region" in text
    assert "99,APAC" in text

    monkeypatch.setenv("REQUIRE_AUTH", "true")
    r_auth = client.post(
        "/preview/xlsx/csv",
        data={"file": (io.BytesIO(raw_xlsx), "multi.xlsx"), "sheet_name": "Orders"},
        content_type="multipart/form-data",
    )
    assert r_auth.status_code == 401

