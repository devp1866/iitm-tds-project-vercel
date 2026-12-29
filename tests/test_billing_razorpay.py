"""Phase 4 tests for Razorpay REST adapter, webhook HMAC verification, replay guard, and UI."""

import hashlib
import hmac
import json
from unittest.mock import MagicMock, patch

import requests

from app import app
from models.repositories import billing_repo, reset_memory_repositories
from services.billing.razorpay_provider import verify_razorpay_webhook


def _sign_rzp(secret: str, raw_body: bytes) -> str:
    return hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()


def test_billing_endpoints_return_503_when_disabled(monkeypatch):
    reset_memory_repositories()
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    monkeypatch.setenv("BILLING_ENABLED", "false")
    client = app.test_client()

    r_order = client.post("/api/v1/billing/orders", json={"sku": "report_pack", "currency": "INR"})
    assert r_order.status_code == 503

    r_hook = client.post("/api/v1/webhooks/razorpay", data=b"{}", content_type="application/json")
    assert r_hook.status_code == 503


def test_order_creation_uses_server_side_sku_and_ignores_spoofed_amount(monkeypatch):
    reset_memory_repositories()
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    monkeypatch.setenv("BILLING_ENABLED", "true")
    monkeypatch.setenv("RAZORPAY_KEY_ID", "rzp_test_dummy_id")
    monkeypatch.setenv("RAZORPAY_KEY_SECRET", "rzp_test_dummy_secret")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"id": "order_test_123"}

    with patch("services.billing.razorpay_provider.requests.post", return_value=mock_resp) as mock_post:
        res = app.test_client().post(
            "/api/v1/billing/orders",
            json={
                "sku": "report_pack",
                "currency": "INR",
                "amount": 1,
                "credits": 9999,
                "plan_tier": "enterprise",
            },
        )
    assert res.status_code == 201
    order = res.get_json()["order"]
    assert order["order_id"] == "order_test_123"
    assert order["amount"] == 49900
    assert order["currency"] == "INR"
    sent_json = mock_post.call_args.kwargs["json"]
    assert sent_json["amount"] == 49900
    assert mock_post.call_args.kwargs["timeout"] == 10


def test_order_creation_handles_gateway_timeout(monkeypatch):
    reset_memory_repositories()
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    monkeypatch.setenv("BILLING_ENABLED", "true")
    monkeypatch.setenv("RAZORPAY_KEY_ID", "rzp_test_dummy_id")
    monkeypatch.setenv("RAZORPAY_KEY_SECRET", "rzp_test_dummy_secret")

    with patch(
        "services.billing.razorpay_provider.requests.post",
        side_effect=requests.exceptions.Timeout("gateway timeout"),
    ):
        res = app.test_client().post("/api/v1/billing/orders", json={"sku": "report_pack", "currency": "USD"})
    assert res.status_code == 503
    assert "timed out" in res.get_json()["error"].lower()


def test_webhook_hmac_replay_protection_and_activation(monkeypatch):
    reset_memory_repositories()
    secret = "test_rzp_webhook_secret_987654"
    monkeypatch.setenv("BILLING_ENABLED", "true")
    monkeypatch.setenv("RAZORPAY_WEBHOOK_SECRET", secret)
    client = app.test_client()

    # Helper constant-time verification check
    assert verify_razorpay_webhook(b"abc", _sign_rzp(secret, b"abc")) is True
    assert verify_razorpay_webhook(b"abc", "deadbeef") is False

    # Bad signature -> 401
    r_bad = client.post(
        "/api/v1/webhooks/razorpay",
        data=b'{"event":"payment.captured"}',
        content_type="application/json",
        headers={"X-Razorpay-Signature": "bad_sig"},
    )
    assert r_bad.status_code == 401

    # Unrelated event -> 200 ignored
    raw_ign = json.dumps({"event": "payment.failed"}).encode("utf-8")
    r_ign = client.post(
        "/api/v1/webhooks/razorpay",
        data=raw_ign,
        content_type="application/json",
        headers={"X-Razorpay-Signature": _sign_rzp(secret, raw_ign)},
    )
    assert r_ign.status_code == 200
    assert r_ign.get_json()["status"] == "ignored"

    # Unknown SKU -> 400 (must NOT poison replay table)
    raw_bad_sku = json.dumps({
        "event": "payment.captured",
        "event_id": "evt_bad_sku",
        "payload": {"payment": {"entity": {"id": "pay_x", "notes": {"owner_id": "u_buy", "sku": "fake_sku"}}}},
    }).encode("utf-8")
    r_bad_sku = client.post(
        "/api/v1/webhooks/razorpay",
        data=raw_bad_sku,
        content_type="application/json",
        headers={"X-Razorpay-Signature": _sign_rzp(secret, raw_bad_sku)},
    )
    assert r_bad_sku.status_code == 400

    # Valid Report Pack capture -> grants 5 credits once; replay -> 200 duplicate no-op.
    raw_pack = json.dumps({
        "event": "payment.captured",
        "payload": {
            "payment": {
                "entity": {
                    "id": "pay_pack_001",
                    "notes": {"owner_id": "u_buy", "sku": "report_pack"},
                }
            }
        },
    }).encode("utf-8")
    headers = {
        "X-Razorpay-Signature": _sign_rzp(secret, raw_pack),
        "X-Razorpay-Event-Id": "evt_pack_001",
    }
    r1 = client.post("/api/v1/webhooks/razorpay", data=raw_pack, content_type="application/json", headers=headers)
    r2 = client.post("/api/v1/webhooks/razorpay", data=raw_pack, content_type="application/json", headers=headers)
    assert r1.status_code == 200 and r1.get_json()["status"] == "processed"
    assert r1.get_json()["credits_added"] == 5
    assert r2.status_code == 200 and r2.get_json()["status"] == "duplicate" and r2.get_json()["granted"] is False
    assert billing_repo.get_credit_balance("u_buy") == 5
    assert billing_repo.get_entitlement("u_buy")["unbranded_exports"] is True

    # Valid Pro subscription charge -> activates Pro entitlement.
    raw_sub = json.dumps({
        "event": "subscription.charged",
        "payload": {
            "subscription": {
                "entity": {
                    "id": "sub_pro_001",
                    "customer_id": "cust_001",
                    "notes": {"owner_id": "u_sub", "sku": "pro_monthly"},
                }
            }
        },
    }).encode("utf-8")
    r_sub = client.post(
        "/api/v1/webhooks/razorpay",
        data=raw_sub,
        content_type="application/json",
        headers={
            "X-Razorpay-Signature": _sign_rzp(secret, raw_sub),
            "X-Razorpay-Event-Id": "evt_sub_001",
        },
    )
    assert r_sub.status_code == 200
    ent_sub = billing_repo.get_entitlement("u_sub")
    assert ent_sub["plan_tier"] == "pro"
    assert ent_sub["unbranded_exports"] is True


def test_pricing_and_workspace_render_phase4_ui(monkeypatch):
    monkeypatch.setenv("BILLING_ENABLED", "false")
    client = app.test_client()

    pricing_html = client.get("/pricing").get_data(as_text=True)
    assert 'id="report-pack-pass"' in pricing_html
    assert "$7–$9" in pricing_html
    assert "₹399–₹499" in pricing_html
    assert "aria-disabled=\"true\"" in pricing_html
    assert "/about#contact" in pricing_html
    assert "BILLING_ENABLED=false" not in pricing_html

    ws_html = client.get("/workspace").get_data(as_text=True)
    assert 'id="ws-credit-strip"' in ws_html
    assert 'id="ws-ledger-details"' in ws_html
    assert 'id="ws-credit-unbranded-pill"' in ws_html
