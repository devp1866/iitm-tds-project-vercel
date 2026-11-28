"""
tests/test_guest_and_sharing.py
Verify guest demo-only restriction when REQUIRE_AUTH=true, session-scoped demo
access, and public share report links when REPORT_SHARING_ENABLED=true.
"""

import io
from unittest.mock import patch

from app import app
from jobs.job_queue import _run_analysis_job
from models import db


def test_guest_cannot_upload_custom_file_but_can_run_demo_csv(monkeypatch):
    """When REQUIRE_AUTH=true, unsigned-in guests are restricted strictly to /submit/demo."""
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    monkeypatch.setenv("ALLOW_GUEST_DEMO", "true")
    monkeypatch.setenv("REPORT_SHARING_ENABLED", "true")
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    db._mock_store.clear()

    guest_client = app.test_client()

    # Custom upload must be rejected for unsigned-in visitors
    res_upload = guest_client.post(
        "/submit",
        data={"file": (io.BytesIO(b"a,b\n1,2\n"), "custom.csv")},
        content_type="multipart/form-data",
    )
    assert res_upload.status_code == 401

    # Missing job or SaaS workspace APIs remain locked
    assert guest_client.get("/status/not-theirs").status_code == 401
    assert guest_client.get("/api/v1/workspaces").status_code == 401

    def _sync_submit(file_path, filename, file_ext, enable_cleaning=False, owner_id="local-dev", sheet_name=None):
        jid = "guest-demo-001"
        db.create_job(jid, filename, file_ext, owner_id=owner_id)
        _run_analysis_job(jid, file_path, filename, file_ext, enable_cleaning, owner_id, sheet_name)
        return jid

    with patch("app.submit_job", side_effect=_sync_submit), \
         patch("jobs.job_queue.generate_story", return_value="## Executive Summary\n- [mrr_usd: mean=1697, n=25, nulls=0]"):
        res_demo = guest_client.post("/submit/demo", json={"enable_cleaning": False})
        assert res_demo.status_code == 202
        demo_job_id = res_demo.get_json()["job_id"]

    # Same guest session can poll & read their demo report and get share_token
    st = guest_client.get(f"/status/{demo_job_id}")
    assert st.status_code == 200
    assert st.get_json()["status"] == "done"

    res = guest_client.get(f"/result/{demo_job_id}")
    assert res.status_code == 200
    body = res.get_json()
    assert body["filename"] == "sample_saas_orders.csv"
    token = body["share_token"]
    assert len(token) > 5

    # Shared report page and API work on the same app host
    page = guest_client.get(f"/report/{token}")
    assert page.status_code == 200
    api = guest_client.get(f"/api/report/{token}")
    assert api.status_code == 200
    assert api.get_json()["filename"] == "sample_saas_orders.csv"

    # A separate visitor without the guest session cookie cannot touch that job_id
    other_client = app.test_client()
    assert other_client.get(f"/result/{demo_job_id}").status_code == 401
