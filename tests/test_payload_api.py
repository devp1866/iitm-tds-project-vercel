"""Tests for GET /api/payload/<job_id> aggregate-only AI payload inspection."""

import json
import sys
import types
from unittest.mock import patch

from app import app
from models import db


def _seed_job(job_id: str, owner_id: str, status: str = "done", canary: str = "CANARY_ROW_LEAK_777"):
    context = {
        "filename": "orders.csv",
        "shape": {"rows": 25, "cols": 3},
        "columns": ["region", "mrr_usd", "seats"],
        "dtypes": {"region": "String", "mrr_usd": "Float64", "seats": "Int64"},
        "numeric_aggregates": {
            "mrr_usd": {"mean": 500.0, "count": 25, "null_count": 0}
        },
        "cat_aggregates": {
            "region": {"unique_count": 3, "null_count": 0, "mode": "NA", "top_values": {"NA": 12}}
        },
        "top_correlations": [],
        "segment_comparisons": [],
        "outliers": {},
        "anomaly_summary": {
            "anomaly_count": 1,
            "anomaly_pct": 4.0,
            "top_anomalies": [{"customer_email": canary, "mrr_usd": 99999}],
            "anomaly_indices": [15],
            "anomaly_scores": [-0.8],
        },
        "clustering": {"k": 2, "cluster_sizes": {0: 20, 1: 5}},
        "column_info": {"region": {"leak": canary}},
        "df_parquet": canary,
        "unexpected_extra": canary,
    }
    db.create_job(job_id, "orders.csv", "csv", owner_id=owner_id)
    if status == "done":
        db.save_report(
            job_id,
            {
                "filename": "orders.csv",
                "readme": "# OK",
                "charts": [],
                "context": context,
                "column_info": context["column_info"],
                "anomaly_data": context["anomaly_summary"],
            },
            owner_id=owner_id,
        )
    db.update_job_status(job_id, status, progress=100 if status == "done" else 25, progress_label="Status")


def _reset_store(monkeypatch):
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    db._mock_store.clear()


def test_payload_api_requires_auth(monkeypatch):
    _reset_store(monkeypatch)
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    monkeypatch.setenv("ALLOW_GUEST_DEMO", "true")
    _seed_job("payload-job-1", "alice")

    res = app.test_client().get("/api/payload/payload-job-1")
    assert res.status_code == 401


def test_payload_api_owner_and_cross_user_isolation(monkeypatch):
    _reset_store(monkeypatch)
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    monkeypatch.setenv("GEMINI_BACKEND", "aistudio")
    monkeypatch.setenv("GEMINI_PRIMARY_MODEL", "gemini-3.5-flash-lite")

    import services.auth as auth_svc

    auth_svc._TOKEN_CACHE.clear()
    monkeypatch.setattr(auth_svc, "_get_db", lambda: object())

    def fake_verify(token, check_revoked=False):
        if token == "alice-tok":
            return {"uid": "alice", "email": "alice@example.com", "email_verified": True}
        if token == "bob-tok":
            return {"uid": "bob", "email": "bob@example.com", "email_verified": True}
        raise ValueError("bad token")

    fake_fb_auth = types.SimpleNamespace(verify_id_token=fake_verify)
    monkeypatch.setitem(sys.modules, "firebase_admin", types.SimpleNamespace(auth=fake_fb_auth))
    monkeypatch.setitem(sys.modules, "firebase_admin.auth", fake_fb_auth)

    canary = "CANARY_NO_LEAK_PAYLOAD_API"
    _seed_job("payload-alice", "alice", status="done", canary=canary)
    _seed_job("payload-running", "alice", status="running")

    client = app.test_client()

    # Cross-user denied with 404
    res_bob = client.get("/api/payload/payload-alice", headers={"Authorization": "Bearer bob-tok"})
    assert res_bob.status_code == 404

    # Incomplete job returns 202
    res_pending = client.get("/api/payload/payload-running", headers={"Authorization": "Bearer alice-tok"})
    assert res_pending.status_code == 202

    # Owner receives sanitized allowlisted payload with Cache-Control: no-store
    res_alice = client.get("/api/payload/payload-alice", headers={"Authorization": "Bearer alice-tok"})
    assert res_alice.status_code == 200
    assert res_alice.headers.get("Cache-Control") == "no-store"

    body = res_alice.get_json()
    assert body["job_id"] == "payload-alice"
    assert body["raw_rows_included"] == 0
    assert body["llm_backend"] == "aistudio"
    assert body["llm_model"] == "gemini-3.5-flash-lite"

    serialized = json.dumps(body)
    assert canary not in serialized
    assert "top_anomalies" not in body["payload"]["anomaly_summary"]
    assert "column_info" not in body["payload"]
    assert "df_parquet" not in body["payload"]
    assert body["payload"]["anomaly_summary"]["anomaly_count"] == 1


def test_payload_api_allows_guest_demo_session(monkeypatch):
    _reset_store(monkeypatch)
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    monkeypatch.setenv("ALLOW_GUEST_DEMO", "true")

    client = app.test_client()
    with patch("app.submit_job", return_value="guest-demo-payload-1") as mock_sub:
        demo_res = client.post("/submit/demo", json={"enable_cleaning": False})
        assert demo_res.status_code == 202
        owner_id = mock_sub.call_args.kwargs["owner_id"]

    _seed_job("guest-demo-payload-1", owner_id, status="done")

    ok = client.get("/api/payload/guest-demo-payload-1")
    assert ok.status_code == 200
    assert ok.headers.get("Cache-Control") == "no-store"
    assert ok.get_json()["raw_rows_included"] == 0

    other_client = app.test_client()
    assert other_client.get("/api/payload/guest-demo-payload-1").status_code == 401
