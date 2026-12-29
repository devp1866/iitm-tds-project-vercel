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
                    "order_id": "order_pack_001",
                    "status": "captured",
                    "amount": 49900,
                    "currency": "INR",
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

    # Paired order.paid event for the SAME payment with a DIFFERENT event_id -> duplicate (H1).
    raw_paired = json.dumps({
        "event": "order.paid",
        "payload": {
            "payment": {"entity": {"id": "pay_pack_001", "status": "captured", "amount": 49900, "currency": "INR"}},
            "order": {"entity": {"id": "order_pack_001", "status": "paid", "amount": 49900, "currency": "INR", "notes": {"owner_id": "u_buy", "sku": "report_pack"}}},
        },
    }).encode("utf-8")
    r_pair = client.post(
        "/api/v1/webhooks/razorpay",
        data=raw_paired,
        content_type="application/json",
        headers={
            "X-Razorpay-Signature": _sign_rzp(secret, raw_paired),
            "X-Razorpay-Event-Id": "evt_order_paid_001",
        },
    )
    assert r_pair.status_code == 200 and r_pair.get_json()["status"] == "duplicate"
    assert billing_repo.get_credit_balance("u_buy") == 5

    # Mismatched amount -> 400 (H2).
    raw_underpaid = json.dumps({
        "event": "payment.captured",
        "payload": {
            "payment": {
                "entity": {
                    "id": "pay_cheap_001",
                    "status": "captured",
                    "amount": 100,
                    "currency": "INR",
                    "notes": {"owner_id": "u_buy", "sku": "report_pack"},
                }
            }
        },
    }).encode("utf-8")
    r_under = client.post(
        "/api/v1/webhooks/razorpay",
        data=raw_underpaid,
        content_type="application/json",
        headers={"X-Razorpay-Signature": _sign_rzp(secret, raw_underpaid), "X-Razorpay-Event-Id": "evt_under_1"},
    )
    assert r_under.status_code == 400
    assert billing_repo.get_credit_balance("u_buy") == 5

    # Valid Team subscription charge -> activates Team; lower-tier charge does NOT downgrade (H2).
    raw_team = json.dumps({
        "event": "subscription.charged",
        "created_at": 1767000000,
        "payload": {
            "subscription": {
                "entity": {
                    "id": "sub_team_001",
                    "customer_id": "cust_001",
                    "status": "active",
                    "notes": {"owner_id": "u_sub", "sku": "team_annual"},
                }
            }
        },
    }).encode("utf-8")
    r_team = client.post(
        "/api/v1/webhooks/razorpay",
        data=raw_team,
        content_type="application/json",
        headers={"X-Razorpay-Signature": _sign_rzp(secret, raw_team), "X-Razorpay-Event-Id": "evt_team_001"},
    )
    assert r_team.status_code == 200
    assert billing_repo.get_entitlement("u_sub")["plan_tier"] == "team"

    raw_down = json.dumps({
        "event": "subscription.charged",
        "created_at": 1767000005,
        "payload": {
            "subscription": {
                "entity": {
                    "id": "sub_pro_001",
                    "customer_id": "cust_001",
                    "status": "active",
                    "notes": {"owner_id": "u_sub", "sku": "pro_monthly"},
                }
            }
        },
    }).encode("utf-8")
    r_down = client.post(
        "/api/v1/webhooks/razorpay",
        data=raw_down,
        content_type="application/json",
        headers={"X-Razorpay-Signature": _sign_rzp(secret, raw_down), "X-Razorpay-Event-Id": "evt_down_001"},
    )
    assert r_down.status_code == 200 and r_down.get_json()["status"] == "ignored_downgrade"
    assert billing_repo.get_entitlement("u_sub")["plan_tier"] == "team"

    # Malformed non-dict JSON array returns 400/200 ignored cleanly instead of 500 (M8).
    raw_arr = b'["not","an","object"]'
    r_arr = client.post(
        "/api/v1/webhooks/razorpay",
        data=raw_arr,
        content_type="application/json",
        headers={"X-Razorpay-Signature": _sign_rzp(secret, raw_arr)},
    )
    assert r_arr.status_code == 200 and r_arr.get_json()["status"] == "ignored"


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


def test_security_audit_regressions(monkeypatch):
    import pytest
    from models import db
    from models.repositories import (
        _MEM_STATE,
        api_keys_repo,
        connectors_repo,
        delete_user_data,
        workspaces_repo,
    )

    reset_memory_repositories()
    monkeypatch.setenv("REQUIRE_AUTH", "true")

    # M2: Subscription with NULL current_period_end fails closed to free.
    _MEM_STATE["subscriptions"]["u_null"] = {
        "owner_id": "u_null",
        "plan_tier": "pro",
        "status": "active",
        "current_period_end": None,
    }
    assert billing_repo.get_entitlement("u_null")["plan_tier"] == "free"

    # H3: Read-only API key cannot POST /submit or DELETE /job/<id>.
    _, raw_ro = api_keys_repo.create_key("u_key", "RO Key", scopes=["read:reports"])
    r_submit = app.test_client().post(
        "/submit",
        headers={"Authorization": f"Bearer {raw_ro}"},
    )
    assert r_submit.status_code == 403

    # H4 + M5: ConnectorRepository rejects SSRF/non-TLS/bad Stripe keys/oversized secrets.
    ws = workspaces_repo.create_workspace("u_key", "Sec WS")
    with pytest.raises(ValueError):
        connectors_repo.create_connector(ws["id"], "u_key", "google_sheets", "Bad", "http://169.254.169.254/latest")
    with pytest.raises(ValueError):
        connectors_repo.create_connector(ws["id"], "u_key", "postgres_ro", "NoSSL", "postgresql://ro@db.example.com:5432/app")
    with pytest.raises(ValueError):
        connectors_repo.create_connector(ws["id"], "u_key", "stripe_ro", "BadKey", "sk_test_1234567890")
    with pytest.raises(ValueError):
        connectors_repo.create_connector(ws["id"], "u_key", "stripe_ro", "Huge", "rk_test_" + ("a" * 5000))

    # H5: delete_user_data clears connectors, metrics, and audit logs.
    monkeypatch.setattr("services.connectors.base.encrypt_credential", lambda v, aad=None: f"enc:{v[:4]}")
    connectors_repo.create_connector(
        ws["id"], "u_key", "stripe_ro", "OK", "rk_test_ValidKey123456",
        config_meta={"resource": "charges", "Password": "must_be_dropped"},
    )
    assert any(c.get("config_meta", {}).get("Password") for c in _MEM_STATE["connectors"].values()) is False
    summary = delete_user_data("u_key")
    assert summary["connectors"] == 1
    assert not _MEM_STATE["connectors"]

    # H6: cancel_job cannot overwrite a job already marked done.
    db._mock_store.clear()
    db.create_job("job_done_race", "a.csv", "csv", owner_id="u_race2")
    assert db.update_job_status("job_done_race", "done", progress=100) is True
    assert db.cancel_job("job_done_race", "u_race2") is False
    assert db.update_job_status("job_done_race", "done", progress=100) is True
    assert db.get_job("job_done_race")["status"] == "done"


def _sign_checkout(secret: str, message: str) -> str:
    return hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()


def test_order_rejects_subscription_and_verify_roundtrip_with_dedupe(monkeypatch):
    reset_memory_repositories()
    key_secret = "rzp_test_secret_xyz"
    wh_secret = "rzp_wh_secret_xyz"
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    monkeypatch.setenv("BILLING_ENABLED", "true")
    monkeypatch.setenv("RAZORPAY_KEY_ID", "rzp_test_id_xyz")
    monkeypatch.setenv("RAZORPAY_KEY_SECRET", key_secret)
    monkeypatch.setenv("RAZORPAY_WEBHOOK_SECRET", wh_secret)
    client = app.test_client()

    # Subscription SKU rejected by /orders
    bad = client.post("/api/v1/billing/orders", json={"sku": "pro_monthly", "currency": "INR"})
    assert bad.status_code == 400

    # Create one-time Report Pack order
    order_resp = MagicMock(status_code=200)
    order_resp.json.return_value = {"id": "order_live_001"}
    with patch("services.billing.razorpay_provider.requests.post", return_value=order_resp):
        r_ord = client.post("/api/v1/billing/orders", json={"sku": "report_pack", "currency": "INR"})
    assert r_ord.status_code == 201
    assert r_ord.get_json()["order"]["checkout_type"] == "order"

    # Tampered signature rejected 401
    r_bad_sig = client.post(
        "/api/v1/billing/verify",
        json={"checkout_id": "order_live_001", "razorpay_payment_id": "pay_001", "razorpay_signature": "bad"},
    )
    assert r_bad_sig.status_code == 401

    # Missing order_id in Razorpay payment response fails closed (400)
    sig = _sign_checkout(key_secret, "order_live_001|pay_001")
    pay_missing_oid = MagicMock(status_code=200)
    pay_missing_oid.json.return_value = {"id": "pay_001", "order_id": None, "status": "captured", "amount": 49900, "currency": "INR"}
    with patch("services.billing.razorpay_provider.requests.get", return_value=pay_missing_oid):
        r_miss = client.post(
            "/api/v1/billing/verify",
            json={"checkout_id": "order_live_001", "razorpay_payment_id": "pay_001", "razorpay_signature": sig},
        )
    assert r_miss.status_code == 400

    # Valid verification grants 5 credits once
    pay_ok = MagicMock(status_code=200)
    pay_ok.json.return_value = {"id": "pay_001", "order_id": "order_live_001", "status": "captured", "amount": 49900, "currency": "INR"}
    with patch("services.billing.razorpay_provider.requests.get", return_value=pay_ok):
        r_ver = client.post(
            "/api/v1/billing/verify",
            json={"checkout_id": "order_live_001", "razorpay_payment_id": "pay_001", "razorpay_signature": sig},
        )
    assert r_ver.status_code == 200
    assert r_ver.get_json()["entitlement"]["report_credits_balance"] == 5

    # Subsequent payment.captured webhook with same payment_id -> duplicate (no double grant)
    raw_wh = json.dumps({
        "event": "payment.captured",
        "payload": {
            "payment": {
                "entity": {
                    "id": "pay_001",
                    "order_id": "order_live_001",
                    "status": "captured",
                    "amount": 49900,
                    "currency": "INR",
                    "notes": {"owner_id": "local-dev", "sku": "report_pack"},
                }
            }
        },
    }).encode("utf-8")
    r_wh = client.post(
        "/api/v1/webhooks/razorpay",
        data=raw_wh,
        content_type="application/json",
        headers={"X-Razorpay-Signature": _sign_rzp(wh_secret, raw_wh), "X-Razorpay-Event-Id": "evt_after_verify"},
    )
    assert r_wh.status_code == 200 and r_wh.get_json()["status"] == "duplicate"
    assert billing_repo.get_credit_balance("local-dev") == 5


def test_subscription_create_verify_cancel_and_webhook_sync(monkeypatch):
    reset_memory_repositories()
    key_secret = "rzp_sub_secret_abc"
    wh_secret = "rzp_sub_wh_abc"
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    monkeypatch.setenv("BILLING_ENABLED", "true")
    monkeypatch.setenv("RAZORPAY_KEY_ID", "rzp_test_sub_id")
    monkeypatch.setenv("RAZORPAY_KEY_SECRET", key_secret)
    monkeypatch.setenv("RAZORPAY_WEBHOOK_SECRET", wh_secret)
    monkeypatch.delenv("RAZORPAY_PLAN_PRO_MONTHLY_INR", raising=False)
    client = app.test_client()

    # Credits SKU rejected by /subscriptions
    assert client.post("/api/v1/billing/subscriptions", json={"sku": "report_pack", "currency": "INR"}).status_code == 400
    # Missing plan_id fails clearly with 503
    r_no_plan = client.post("/api/v1/billing/subscriptions", json={"sku": "pro_monthly", "currency": "INR"})
    assert r_no_plan.status_code == 503
    assert "RAZORPAY_PLAN_PRO_MONTHLY_INR" in r_no_plan.get_json()["error"]

    monkeypatch.setenv("RAZORPAY_PLAN_PRO_MONTHLY_INR", "plan_pro_m_inr")
    sub_create = MagicMock(status_code=200)
    sub_create.json.return_value = {"id": "sub_live_001"}
    with patch("services.billing.razorpay_provider.requests.post", return_value=sub_create):
        r_sub = client.post("/api/v1/billing/subscriptions", json={"sku": "pro_monthly", "currency": "INR"})
    assert r_sub.status_code == 201
    assert r_sub.get_json()["subscription"]["subscription_id"] == "sub_live_001"

    # Reversed Razorpay subscription HMAC formula: payment_id|subscription_id
    wrong_order_sig = _sign_checkout(key_secret, "sub_live_001|pay_sub_001")
    r_wrong = client.post(
        "/api/v1/billing/verify",
        json={"checkout_id": "sub_live_001", "razorpay_payment_id": "pay_sub_001", "razorpay_signature": wrong_order_sig},
    )
    assert r_wrong.status_code == 401

    good_sig = _sign_checkout(key_secret, "pay_sub_001|sub_live_001")

    def _fake_get(url, **kw):
        m = MagicMock(status_code=200)
        if "/payments/" in url:
            m.json.return_value = {"id": "pay_sub_001", "status": "captured", "amount": 69900, "currency": "INR", "customer_id": "cust_sub_1"}
        else:
            m.json.return_value = {"id": "sub_live_001", "status": "active", "plan_id": "plan_pro_m_inr", "customer_id": "cust_sub_1"}
        return m

    def _fake_cancel(url, **kw):
        m = MagicMock(status_code=200)
        m.json.return_value = {"id": "sub_live_001", "status": "active"}
        return m

    with patch("services.billing.razorpay_provider.requests.get", side_effect=_fake_get):
        r_ver = client.post(
            "/api/v1/billing/verify",
            json={"checkout_id": "sub_live_001", "razorpay_payment_id": "pay_sub_001", "razorpay_signature": good_sig},
        )
    assert r_ver.status_code == 200
    ent = r_ver.get_json()["entitlement"]
    assert ent["plan_tier"] == "pro" and ent["has_active_subscription"] is True and ent["can_cancel"] is True

    # Status endpoint reflects configured plan & active tier
    st = client.get("/api/v1/billing/status")
    assert st.status_code == 200
    assert st.get_json()["catalog"]["pro_monthly"]["configured"]["INR"] is True
    assert st.get_json()["catalog"]["team_annual"]["configured"]["USD"] is False

    # Cancel renewal keeps paid access through current_period_end
    with patch("services.billing.razorpay_provider.requests.post", side_effect=_fake_cancel):
        r_can = client.post("/api/v1/billing/subscription/cancel")
    assert r_can.status_code == 200
    c_ent = r_can.get_json()["entitlement"]
    assert c_ent["plan_tier"] == "pro"
    assert c_ent["cancel_at_period_end"] is True
    assert c_ent["can_cancel"] is False

    # subscription.cancelled webhook also preserves access while period remains
    raw_c = json.dumps({
        "event": "subscription.cancelled",
        "payload": {"subscription": {"entity": {"id": "sub_live_001", "notes": {"owner_id": "local-dev"}}}},
    }).encode("utf-8")
    r_cwh = client.post(
        "/api/v1/webhooks/razorpay",
        data=raw_c,
        content_type="application/json",
        headers={"X-Razorpay-Signature": _sign_rzp(wh_secret, raw_c)},
    )
    assert r_cwh.status_code == 200
    assert billing_repo.get_entitlement("local-dev")["plan_tier"] == "pro"
    assert billing_repo.get_entitlement("local-dev")["cancel_at_period_end"] is True


def test_pricing_csp_and_checkout_script_gated_by_flag(monkeypatch):
    client = app.test_client()
    monkeypatch.setenv("BILLING_ENABLED", "false")
    r_off = client.get("/pricing")
    assert "checkout.razorpay.com" not in r_off.headers.get("Content-Security-Policy", "")
    assert "js/billing.js" not in r_off.get_data(as_text=True)

    monkeypatch.setenv("BILLING_ENABLED", "true")
    r_on = client.get("/pricing")
    csp = r_on.headers.get("Content-Security-Policy", "")
    assert "https://checkout.razorpay.com" in csp
    assert "https://cdn.razorpay.com" in csp
    assert "https://api.razorpay.com" in csp
    html_on = r_on.get_data(as_text=True)
    assert "js/billing.js" in html_on
    assert 'id="pricing-account-bar"' in html_on
    assert "$8" in html_on and "₹499" in html_on


def test_alembic_0009_upgrade_and_downgrade_sql():
    import subprocess, sys
    up = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head", "--sql"], capture_output=True, text=True, check=False)
    assert up.returncode == 0, up.stderr
    assert "autolysis_billing_checkouts" in up.stdout
    down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0009_billing_checkouts:0008_connector_test_status", "--sql"],
        capture_output=True, text=True, check=False,
    )
    assert down.returncode == 0, down.stderr
    assert "DROP TABLE autolysis_billing_checkouts" in down.stdout
