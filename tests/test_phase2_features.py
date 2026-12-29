"""
tests/test_phase2_features.py
Tests for Phase 2 multi-format support, delimiter sniffing, Unicode filenames,
CSV formula-injection protection, cleaned CSV export, and LLM story fallback.
"""

import io
import json
import base64
from unittest.mock import patch, MagicMock
import polars as pl
import pytest

from app import app, _sanitize_display_filename
from models.db import create_job, save_report, update_job_status
from services.analysis import read_dataset, sanitize_csv_frame, _clean_column_names
from services.llm import generate_story, _is_valid_story


def test_read_dataset_semicolon_csv_and_bom_dedup(tmp_path):
    """Auto-detect semicolon delimiter, strip BOM, and deduplicate column names."""
    path = tmp_path / "europe_sales.csv"
    path.write_text("\ufeffregion;amount;amount\nDE;120.5;10\nFR;200.0;20\n", encoding="utf-8")

    df = read_dataset(str(path), "csv")
    assert df.columns[0] == "region"
    assert df.columns[1] == "amount"
    assert len(df.columns) == 3
    assert len(set(df.columns)) == 3
    assert df.height == 2
    assert df["amount"].to_list() == [120.5, 200.0]

    # Verify _clean_column_names also strips BOM/whitespace cleanly
    dirty = pl.DataFrame({"\ufeff id ": [1], " ": [2]})
    cleaned = _clean_column_names(dirty)
    assert cleaned.columns == ["id", "column_2"]


def test_read_dataset_tsv_json_ndjson_parquet(tmp_path):
    """Support TSV, JSON array, NDJSON, and Parquet natively via Polars."""
    tsv = tmp_path / "data.tsv"
    tsv.write_text("col_a\tcol_b\n1\tx\n2\ty\n", encoding="utf-8")
    assert read_dataset(str(tsv), "tsv").shape == (2, 2)

    js = tmp_path / "data.json"
    js.write_text(json.dumps([{"a": 1, "b": "hi"}, {"a": 2, "b": "yo"}]), encoding="utf-8")
    assert read_dataset(str(js), "json").shape == (2, 2)

    ndjs = tmp_path / "lines.json"
    ndjs.write_text('{"a": 1, "b": "x"}\n{"a": 2, "b": "y"}\n', encoding="utf-8")
    assert read_dataset(str(ndjs), "json").shape == (2, 2)

    pq = tmp_path / "data.parquet"
    pl.DataFrame({"k": [1, 2, 3], "v": ["a", "b", "c"]}).write_parquet(pq)
    assert read_dataset(str(pq), "parquet").shape == (3, 2)


def test_sanitize_csv_frame_neutralizes_formula_injection():
    """Dangerous leading characters (=, +, -, @, tab, cr) get prefixed with quote."""
    df = pl.DataFrame({
        "name": ["Alice", "=CMD()", "+1+1", "-2+3", "@SUM(A1)", "\tevil", "normal"],
        "val": [1, 2, 3, 4, 5, 6, 7],
    })
    csv_text = sanitize_csv_frame(df).decode("utf-8")
    lines = csv_text.strip().splitlines()
    assert lines[1].startswith("Alice,")
    assert "'=CMD()" in lines[2]
    assert "'+1+1" in lines[3]
    assert "'-2+3" in lines[4]
    assert "'@SUM(A1)" in lines[5]
    assert "'\tevil" in lines[6]
    assert lines[7].startswith("normal,")


def test_sanitize_display_filename_preserves_unicode_and_strips_traversal():
    """Unicode filenames survive safely while path traversal is stripped."""
    assert _sanitize_display_filename("डेटा_2026.csv", "csv") == "डेटा_2026.csv"
    assert _sanitize_display_filename("продажи.json", "json") == "продажи.json"
    assert _sanitize_display_filename("../../secret/report.tsv", "tsv") == "report.tsv"


def test_export_cleaned_csv_owner_scoped_and_sanitized(monkeypatch):
    """GET /export/cleaned/<job_id> returns formula-safe CSV with no-store cache."""
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    df = pl.DataFrame({"col": ["=1+1", "safe"], "num": [10, 20]})
    buf = io.BytesIO()
    df.write_parquet(buf)
    pq_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    create_job("job_clean_1", "डेटा.csv", "csv", owner_id="local-dev")
    save_report(
        "job_clean_1",
        {
            "filename": "डेटा.csv",
            "readme": "# Report",
            "charts": [],
            "context": {"cleaning_report": {"rows_before": 3, "rows_after": 2, "cols_before": 2, "cols_after": 2, "actions": ["Removed 1 duplicate"]}},
            "column_info": {},
            "anomaly_data": {},
            "df_parquet": pq_b64,
        },
        owner_id="local-dev",
    )
    update_job_status("job_clean_1", "done", progress=100, progress_label="Done")

    client = app.test_client()
    res = client.get("/export/cleaned/job_clean_1")
    assert res.status_code == 200
    assert res.headers.get("Cache-Control") == "no-store"
    body = res.data.decode("utf-8")
    assert "'=1+1" in body

    # Other user cannot download
    create_job("job_clean_other", "other.csv", "csv", owner_id="user_b")
    update_job_status("job_clean_other", "done", progress=100, progress_label="Done")
    res_forbidden = client.get("/export/cleaned/job_clean_other")
    assert res_forbidden.status_code == 404


def test_generate_story_falls_back_when_llm_returns_empty():
    """Invalid or empty LLM narrative triggers deterministic statistical fallback."""
    assert _is_valid_story("") is False
    assert _is_valid_story("short") is False

    mock_response = MagicMock()
    mock_response.text = ""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    context = {
        "filename": "sales.csv",
        "shape": {"rows": 50, "cols": 3},
        "columns": ["revenue", "cost", "region"],
        "numeric_aggregates": {"revenue": {"count": 50, "mean": 100.0, "median": 95.0, "min": 10.0, "max": 200.0, "null_count": 0}},
        "cat_aggregates": {},
        "outliers": {},
        "anomaly_summary": {"anomaly_count": 2, "anomaly_pct": 4.0},
        "clustering": {"k": 2, "cluster_sizes": {0: 30, 1: 20}},
        "top_correlations": [],
    }
    with patch("services.llm._get_client", return_value=mock_client), \
         patch("services.llm._cache_get", return_value=None):
        story = generate_story(context)

    assert "## Executive Summary" in story
    assert "## Key Statistics & Patterns" in story
    assert "sales.csv" in story


def test_metrics_endpoint_and_trace_context(monkeypatch):
    """GET /metrics exposes operational counters, optional token gate, and W3C traceparent."""
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    client = app.test_client()
    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    res = client.get("/metrics", headers={"traceparent": f"00-{trace_id}-00f067aa0ba902b7-01"})
    assert res.status_code == 200
    assert res.headers.get("X-Trace-ID") == trace_id
    payload = res.get_json()
    assert payload["http"]["requests_total"] >= 1
    assert "jobs" in payload and "llm" in payload

    monkeypatch.setenv("METRICS_TOKEN", "secret-ops-token")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer secret-ops-token"}).status_code == 200

