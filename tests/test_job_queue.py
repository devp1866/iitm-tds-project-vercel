"""
tests/test_job_queue.py
Unit tests for the async analysis job pipeline (Polars-aware).
"""

import io
import os
import pytest
import polars as pl
from unittest.mock import patch, MagicMock
from jobs import job_queue
from jobs.job_queue import submit_job, _run_analysis_job, JobCapacityError


@pytest.fixture(autouse=True)
def _reset_job_slots(monkeypatch):
    monkeypatch.setenv("JOB_QUEUE_MODE", "thread")
    monkeypatch.setenv("MAX_CONCURRENT_JOBS", "1")
    job_queue._active_jobs = 0
    yield
    job_queue._active_jobs = 0


@patch("jobs.job_queue.threading.Thread")
@patch("jobs.job_queue.create_job")
def test_submit_job(mock_create_job, mock_thread):
    """Test job submission creates a job and starts a thread."""
    mock_thread_instance = MagicMock()
    mock_thread.return_value = mock_thread_instance

    job_id = submit_job("fake_path.csv", "fake_path.csv", "csv")

    assert job_id is not None
    assert isinstance(job_id, str)
    mock_create_job.assert_called_once_with(job_id, "fake_path.csv", "csv")
    mock_thread.assert_called_once()
    mock_thread_instance.start.assert_called_once()


@patch("jobs.job_queue.update_job_status")
@patch("jobs.job_queue.save_report")
@patch("jobs.job_queue.generate_story")
@patch("jobs.job_queue.generate_smart_charts")
@patch("jobs.job_queue.read_dataset")
@patch("os.remove")
@patch("os.path.exists")
def test_run_analysis_job_success(
    mock_exists, mock_remove, mock_read, mock_charts,
    mock_story, mock_save, mock_update
):
    """Test the full background analysis pipeline runs sequentially."""
    mock_exists.return_value = True

    # Mock Polars DataFrame (minimal — analysis functions will run on it)
    df = pl.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
                       "B": ["x", "y", "z", "a", "b", "c", "d", "e", "f", "g", "h"]})
    mock_read.return_value = df

    # Mock downstream services
    mock_charts.return_value = [{"data": [], "layout": {}}]
    mock_story.return_value = "This is a great dataset."
    mock_save.return_value = "fake_share_token"

    _run_analysis_job("job_123", "fake.csv", "fake.csv", "csv", False)

    mock_read.assert_called_once_with("fake.csv", "csv")
    mock_story.assert_called_once()
    mock_save.assert_called_once()

    # Final status should be 'done'
    mock_update.assert_called_with(
        "job_123", "done", progress=100, progress_label="Analysis complete!"
    )

    # Temp file should be cleaned up
    mock_remove.assert_called_once_with("fake.csv")


@patch("jobs.job_queue.update_job_status")
@patch("jobs.job_queue.save_report")
@patch("jobs.job_queue.generate_story")
@patch("jobs.job_queue.generate_smart_charts")
@patch("jobs.job_queue.auto_clean")
@patch("jobs.job_queue.read_dataset")
@patch("os.remove")
@patch("os.path.exists")
def test_run_analysis_job_with_cleaning(
    mock_exists, mock_remove, mock_read, mock_clean,
    mock_charts, mock_story, mock_save, mock_update
):
    """Test the pipeline with auto-cleaning enabled."""
    mock_exists.return_value = True

    df = pl.DataFrame({
        "A": [1.0] * 11,
        "B": ["x"] * 11,
    })
    clean_df = df  # cleaning returns same df in this mock
    mock_read.return_value = df
    mock_clean.return_value = (clean_df, {"actions": ["Removed 0 duplicates"], "rows_before": 11,
                                          "rows_after": 11, "cols_before": 2, "cols_after": 2,
                                          "dropped_columns": [], "imputed_columns": [], "duplicates_removed": 0})
    mock_charts.return_value = []
    mock_story.return_value = "Clean dataset."
    mock_save.return_value = "token_123"

    _run_analysis_job("job_456", "fake.csv", "fake.csv", "csv", enable_cleaning=True)

    mock_clean.assert_called_once()
    mock_update.assert_called_with(
        "job_456", "done", progress=100, progress_label="Analysis complete!"
    )


def test_build_full_readme_includes_methodology_and_limitations():
    """Verify every generated report includes transparent methodology and limitations."""
    from jobs.job_queue import _build_full_readme

    df = pl.DataFrame({
        "revenue": [100.0, 200.0, None, 400.0],
        "region": ["North", "South", "East", "West"],
    })
    md = _build_full_readme("AI story summary.", df, "sales.csv", anomaly_data={"anomaly_count": 0})

    assert "# Analysis Report — `sales.csv`" in md
    assert "Methodology & Limitations" in md
    assert "Isolation Forest" in md
    assert "Limitations:" in md
    assert "Missing Values" in md


@patch("jobs.job_queue.threading.Thread")
@patch("jobs.job_queue.create_job")
def test_submit_job_auto_mode_falls_back_to_thread_without_worker(mock_create_job, mock_thread, tmp_path, monkeypatch):
    """When JOB_QUEUE_MODE=auto and no Redis worker heartbeat exists, run in local thread."""
    monkeypatch.setenv("JOB_QUEUE_MODE", "auto")
    f = tmp_path / "sample.csv"
    f.write_text("a,b\n1,2\n", encoding="utf-8")

    fake_queue = MagicMock()
    fake_queue.exists.return_value = 0

    with patch("jobs.job_queue._get_redis", return_value=fake_queue):
        submit_job(str(f), "sample.csv", "csv")

    fake_queue.rpush.assert_not_called()
    mock_thread.assert_called_once()

    # With active worker heartbeat, submit_job enqueues onto Redis
    fake_queue.exists.return_value = 1
    mock_thread.reset_mock()
    with patch("jobs.job_queue._get_redis", return_value=fake_queue):
        submit_job(str(f), "sample.csv", "csv")

    fake_queue.rpush.assert_called_once()
    mock_thread.assert_not_called()


@patch("jobs.job_queue.threading.Thread")
@patch("jobs.job_queue.create_job")
def test_submit_job_enforces_max_concurrent_jobs(mock_create_job, mock_thread):
    """Second concurrent in-process job raises JobCapacityError instead of OOMing."""
    mock_thread.return_value = MagicMock()
    jid1 = submit_job("a.csv", "a.csv", "csv")
    assert jid1

    with pytest.raises(JobCapacityError, match="currently analyzing"):
        submit_job("b.csv", "b.csv", "csv")

    # Only the first job was created
    mock_create_job.assert_called_once()

    # Releasing the slot allows the next submission
    job_queue._release_job_slot()
    jid2 = submit_job("b.csv", "b.csv", "csv")
    assert jid2


def test_submit_route_returns_429_on_job_capacity_error(monkeypatch):
    """POST /submit returns 429 + Retry-After when concurrency cap is hit."""
    from app import app

    monkeypatch.setenv("REQUIRE_AUTH", "false")
    with patch("app.submit_job", side_effect=JobCapacityError("Busy now.")):
        res = app.test_client().post(
            "/submit",
            data={"file": (io.BytesIO(b"a,b\n1,2\n"), "test.csv")},
            content_type="multipart/form-data",
        )
    assert res.status_code == 429
    assert res.headers.get("Retry-After") == "15"
    assert "Busy" in res.get_json()["error"]


def test_build_full_readme_uses_dynamic_model_label(monkeypatch):
    """Methodology table uses configured GEMINI_PRIMARY_MODEL rather than stale hardcoded names."""
    from jobs.job_queue import _build_full_readme

    monkeypatch.setenv("GEMINI_PRIMARY_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_BACKEND", "vertex")
    df = pl.DataFrame({"x": [1.0, 2.0]})
    md = _build_full_readme("Story.", df, "sales.csv")
    assert "gemini-3.5-flash-lite" in md
    assert "vertex" in md
    assert "Gemini 3.8 Flash" not in md
    assert "Gemini 2.0 Flash" not in md
