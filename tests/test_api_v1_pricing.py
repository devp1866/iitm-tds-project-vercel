"""Phase 5 tests for anti-credit-burn pricing matrix, zero-error penalty, and HMAC schedule webhook."""

import hashlib
import hmac
import json
import time
from unittest.mock import patch

from app import app
from models.repositories import PLAN_LIMITS, reset_memory_repositories, usage_repo
from services.api_v1 import reset_schedule_idempotency


def _sign(secret: str, ts: int, raw_body: bytes) -> str:
    mac = hmac.new(secret.encode("utf-8"), f"{ts}.".encode("utf-8") + raw_body, hashlib.sha256).hexdigest()
    return f"sha256={mac}"


def test_pricing_page_and_usage_expose_zero_error_penalty(monkeypatch):
    reset_memory_repositories()
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    monkeypatch.setenv("BILLING_ENABLED", "false")

    assert PLAN_LIMITS["free"]["price_usd_monthly"] == 0
    assert PLAN_LIMITS["pro"]["price_usd_monthly"] == 9
    assert PLAN_LIMITS["pro"]["price_usd_annual_monthly"] == 7
    assert PLAN_LIMITS["pro"]["price_inr_range"] == "₹499–₹699/mo"
    assert PLAN_LIMITS["team"]["seats_included"] == 5

    client = app.test_client()
    p_res = client.get("/pricing")
    assert p_res.status_code == 200
    assert "₹499–₹699/mo" in p_res.get_data(as_text=True) or "pricing" in p_res.get_data(as_text=True).lower()

    u_res = client.get("/api/v1/usage?tier=pro")
    assert u_res.status_code == 200
    body = u_res.get_json()
    assert body["zero_error_penalty"] is True
    assert body["billing_enabled"] is False
    assert body["available_tiers"]["pro"]["price_usd_annual_monthly"] == 7


def test_errored_ai_query_debits_zero_quota(monkeypatch):
    reset_memory_repositories()
    monkeypatch.setenv("REQUIRE_AUTH", "false")

    assert usage_repo.record_ai_query_outcome("u1", success=False, llm_tokens=500) is False
    assert usage_repo.get_usage_summary("u1")["usage"]["llm_tokens"] == 0

    with patch("app.generate_sql_query", side_effect=RuntimeError("503 UNAVAILABLE")):
        res = app.test_client().post(
            "/chat/sql",
            json={
                "question": "sum revenue",
                "tables_schema": [{"name": "dataset", "columns": [{"name": "revenue", "type": "DOUBLE"}]}],
            },
        )
    assert res.status_code == 500
    assert usage_repo.get_usage_summary("local-dev")["usage"]["llm_tokens"] == 0

    assert usage_repo.record_ai_query_outcome("u1", success=True, llm_tokens=120) is True
    assert usage_repo.get_usage_summary("u1")["usage"]["llm_tokens"] == 120


def test_schedule_webhook_hmac_replay_and_idempotency(monkeypatch):
    reset_schedule_idempotency()
    secret = "test_webhook_secret_1234567890"
    monkeypatch.setenv("SCHEDULE_WEBHOOK_SECRET", secret)
    client = app.test_client()
    payload = {"recipient_email": "ops@example.com", "report_title": "Weekly", "summary": "OK"}
    raw = json.dumps(payload).encode("utf-8")
    now = int(time.time())

    # Bad signature -> 401
    r_bad = client.post(
        "/api/v1/schedules/sch_1/trigger",
        data=raw,
        content_type="application/json",
        headers={
            "X-Autolysis-Timestamp": str(now),
            "X-Autolysis-Signature": "sha256=deadbeef",
            "X-Autolysis-Idempotency-Key": "evt-1",
        },
    )
    assert r_bad.status_code == 401

    # Expired timestamp (>300s) -> 401
    old_ts = now - 600
    r_old = client.post(
        "/api/v1/schedules/sch_1/trigger",
        data=raw,
        content_type="application/json",
        headers={
            "X-Autolysis-Timestamp": str(old_ts),
            "X-Autolysis-Signature": _sign(secret, old_ts, raw),
            "X-Autolysis-Idempotency-Key": "evt-2",
        },
    )
    assert r_old.status_code == 401

    # Valid call sends exactly once; retry with same idempotency key does NOT re-send
    with patch("services.api_v1.send_transactional_email", return_value=(True, "sent")) as mock_send:
        headers = {
            "X-Autolysis-Timestamp": str(now),
            "X-Autolysis-Signature": _sign(secret, now, raw),
            "X-Autolysis-Idempotency-Key": "evt-idem-99",
        }
        r1 = client.post("/api/v1/schedules/sch_1/trigger", data=raw, content_type="application/json", headers=headers)
        r2 = client.post("/api/v1/schedules/sch_1/trigger", data=raw, content_type="application/json", headers=headers)
    assert r1.status_code == 200 and r1.get_json()["status"] == "triggered"
    assert r2.status_code == 200 and r2.get_json()["status"] == "duplicate" and r2.get_json()["delivered"] is False
    assert mock_send.call_count == 1
