"""
tests/test_phase2_e2e_and_xlsx.py
Phase 2 completion tests: XLSX multi-sheet selection, segment comparisons,
full-stack E2E upload→result→chat→export flow, and concurrent job load safety.
"""

import io
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import openpyxl
import polars as pl

from app import app
from jobs.job_queue import _run_analysis_job
from models import db
from services.analysis import (
    list_excel_sheets,
    read_dataset,
    get_column_info,
    detect_outliers_iqr,
    detect_anomalies_ml,
    perform_clustering,
    build_analysis_context,
)


def _make_workbook_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Summary"
    ws1.append(["region", "revenue", "orders"])
    for r in ["North", "South", "East", "West"] * 4:
        ws1.append([r, 1200.0 if r == "North" else 650.0, 12])

    ws2 = wb.create_sheet("Customers")
    ws2.append(["customer_id", "tier", "spend"])
    tiers = ["Enterprise", "Pro", "Starter"]
    for i in range(15):
        tier = tiers[i % 3]
        spend = 5000.0 if tier == "Enterprise" else (1200.0 if tier == "Pro" else 200.0)
        ws2.append([f"C-{i}", tier, spend + i])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_xlsx_sheet_listing_preview_and_reading(tmp_path, monkeypatch):
    """XLSX supports listing sheets, /preview/xlsx endpoint, and reading specific sheets."""
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    xlsx_bytes = _make_workbook_bytes()
    xlsx_path = tmp_path / "workbook.xlsx"
    xlsx_path.write_bytes(xlsx_bytes)

    sheets = list_excel_sheets(str(xlsx_path))
    assert sheets == ["Summary", "Customers"]

    df_customers = read_dataset(str(xlsx_path), "xlsx", sheet_name="Customers")
    assert df_customers.columns == ["customer_id", "tier", "spend"]
    assert df_customers.height == 15

    client = app.test_client()
    res = client.post(
        "/preview/xlsx",
        data={
            "file": (io.BytesIO(xlsx_bytes), "workbook.xlsx"),
            "sheet_name": "Customers",
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    payload = res.get_json()
    assert payload["sheets"] == ["Summary", "Customers"]
    assert payload["selected_sheet"] == "Customers"
    assert payload["columns"] == ["customer_id", "tier", "spend"]
    assert len(payload["rows"]) == 15


def test_segment_comparisons_in_analysis_context():
    """build_analysis_context includes grouped numeric segment comparisons."""
    df = pl.DataFrame({
        "tier": ["Enterprise", "Enterprise", "Pro", "Pro", "Starter", "Starter"] * 3,
        "revenue": [5000.0, 4800.0, 1200.0, 1100.0, 200.0, 180.0] * 3,
        "seats": [50, 48, 12, 10, 2, 2] * 3,
    })
    ctx = build_analysis_context(
        df,
        get_column_info(df),
        detect_outliers_iqr(df),
        detect_anomalies_ml(df),
        perform_clustering(df),
        "segments.csv",
    )
    segs = ctx.get("segment_comparisons", [])
    assert len(segs) >= 1
    rev_by_tier = next(s for s in segs if s["group_by"] == "tier" and s["metric"] == "revenue")
    assert rev_by_tier["groups"][0]["segment"] == "Enterprise"
    assert rev_by_tier["groups"][0]["mean"] > rev_by_tier["groups"][-1]["mean"]


def test_e2e_upload_to_result_chat_and_export(tmp_path, monkeypatch):
    """End-to-end flow: /submit CSV -> analysis -> /status -> /result -> /chat -> /export/cleaned -> /metrics."""
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    db._mock_store.clear()

    csv_path = tmp_path / "orders.csv"
    rows = ["segment,amount,quantity"] + [
        f"{'Enterprise' if i % 2 == 0 else 'Pro'},{100.0 + i * 10},{i + 1}"
        for i in range(15)
    ]
    csv_bytes = "\n".join(rows).encode("utf-8")
    csv_path.write_bytes(csv_bytes)

    def _run_inline_submit(job_id, file_path, filename, file_ext, enable_cleaning=False, owner_id="local-dev", sheet_name=None):
        _run_analysis_job(job_id, file_path, filename, file_ext, enable_cleaning, owner_id, sheet_name)

    def _sync_submit(file_path, filename, file_ext, enable_cleaning=False, owner_id="local-dev", sheet_name=None):
        jid = "e2e-job-001"
        db.create_job(jid, filename, file_ext, owner_id=owner_id)
        _run_inline_submit(jid, file_path, filename, file_ext, enable_cleaning, owner_id, sheet_name)
        return jid

    client = app.test_client()
    with patch("app.submit_job", side_effect=_sync_submit), \
         patch("jobs.job_queue.generate_story", return_value="## Executive Summary\n- [amount: mean=170.0, n=15, nulls=0]"), \
         patch("app.chat_with_data", return_value="Mean amount is 170.0."):
        sub = client.post(
            "/submit",
            data={"file": (io.BytesIO(csv_bytes), "orders.csv"), "enable_cleaning": "true"},
            content_type="multipart/form-data",
        )
        assert sub.status_code == 202
        job_id = sub.get_json()["job_id"]

        st = client.get(f"/status/{job_id}")
        assert st.status_code == 200
        assert st.get_json()["status"] == "done"

        res = client.get(f"/result/{job_id}")
        assert res.status_code == 200
        body = res.get_json()
        assert body["has_cleaned_csv"] is True
        assert body["cleaning_report"] is not None
        assert "Methodology & Limitations" in body["readme"]

        chat = client.post("/chat", json={"job_id": job_id, "messages": [{"role": "user", "content": "What is mean amount?"}]})
        assert chat.status_code == 200
        assert "170.0" in chat.get_json()["reply"]

        cleaned = client.get(f"/export/cleaned/{job_id}")
        assert cleaned.status_code == 200
        assert b"segment,amount,quantity" in cleaned.data

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert metrics.get_json()["jobs"]["completed"] >= 1


def test_concurrent_jobs_load_safety(tmp_path, monkeypatch):
    """Concurrent analysis jobs run cleanly without cross-job interference or file leaks."""
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    db._mock_store.clear()

    def _run_one(idx: int) -> str:
        p = tmp_path / f"concurrent_{idx}.csv"
        lines = ["x,y"] + [f"{i},{i * 2 + idx}" for i in range(15)]
        p.write_text("\n".join(lines), encoding="utf-8")
        jid = f"conc-job-{idx}"
        db.create_job(jid, p.name, "csv", owner_id="local-dev")
        _run_analysis_job(jid, str(p), p.name, "csv", enable_cleaning=False, owner_id="local-dev")
        job = db.get_job(jid, "local-dev")
        assert job["status"] == "done"
        assert not p.exists()
        return jid

    with patch("jobs.job_queue.generate_story", return_value="## Executive Summary\n- OK"):
        with ThreadPoolExecutor(max_workers=5) as pool:
            ids = list(pool.map(_run_one, range(5)))
    assert len(set(ids)) == 5
