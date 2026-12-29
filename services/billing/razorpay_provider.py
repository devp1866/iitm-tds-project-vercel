"""
services/billing/razorpay_provider.py — Production-Grade Razorpay REST Adapter
Supports both one-time Orders (`credits` SKUs) and recurring Subscriptions (`pro`/`team` SKUs)
using stdlib HMAC-SHA256 + `requests` (zero extra SDK, 10s timeout).

Security invariants:
  - Server-side SKU catalog & env-configured Plan IDs ONLY (never trusts client amounts/plan IDs).
  - Constant-time HMAC-SHA256 verification on webhooks AND Checkout callbacks using SERVER IDs.
  - Server-to-server GET verification before granting entitlements.
  - Never logs API secrets, webhook secrets, or card details.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import uuid

import requests
import structlog

from services.billing.base import (
    BILLING_SKUS,
    get_razorpay_plan_env_name,
    get_razorpay_plan_id,
)

logger = structlog.get_logger()

RAZORPAY_API_BASE = "https://api.razorpay.com/v1"
RAZORPAY_ORDERS_URL = f"{RAZORPAY_API_BASE}/orders"
RAZORPAY_SUBSCRIPTIONS_URL = f"{RAZORPAY_API_BASE}/subscriptions"
RAZORPAY_PLANS_URL = f"{RAZORPAY_API_BASE}/plans"
_HTTP_TIMEOUT_S = 10
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_]{6,64}$")


def verify_razorpay_webhook(raw_body: bytes, signature_header: str) -> bool:
    """Verify Razorpay X-Razorpay-Signature using constant-time HMAC-SHA256."""
    secret = os.getenv("RAZORPAY_WEBHOOK_SECRET", "").strip()
    provided = (signature_header or "").strip()
    if not secret or not provided:
        return False
    expected = hmac.new(secret.encode("utf-8"), raw_body or b"", hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, provided)


def _verify_checkout_hmac(message: str, signature: str) -> bool:
    secret = os.getenv("RAZORPAY_KEY_SECRET", "").strip()
    provided = (signature or "").strip()
    if not secret or not provided or not message:
        return False
    expected = hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, provided)


def verify_razorpay_order_signature(server_order_id: str, payment_id: str, signature: str) -> bool:
    """Razorpay Standard Orders formula: HMAC-SHA256(order_id + '|' + payment_id, key_secret)."""
    if not server_order_id or not payment_id:
        return False
    return _verify_checkout_hmac(f"{server_order_id}|{payment_id}", signature)


def verify_razorpay_subscription_signature(payment_id: str, server_subscription_id: str, signature: str) -> bool:
    """Razorpay Subscriptions formula: HMAC-SHA256(payment_id + '|' + subscription_id, key_secret)."""
    if not payment_id or not server_subscription_id:
        return False
    return _verify_checkout_hmac(f"{payment_id}|{server_subscription_id}", signature)


class RazorpayProvider:
    name = "razorpay"

    def _credentials(self) -> tuple[str, str]:
        key_id = os.getenv("RAZORPAY_KEY_ID", "").strip()
        key_secret = os.getenv("RAZORPAY_KEY_SECRET", "").strip()
        if not (key_id and key_secret):
            raise RuntimeError("RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET are not configured.")
        return key_id, key_secret

    def _request_json(self, method: str, url: str, op_name: str, payload: dict | None = None, params: dict | None = None) -> dict:
        key_id, key_secret = self._credentials()
        try:
            if method.upper() == "POST":
                resp = requests.post(
                    url,
                    auth=(key_id, key_secret),
                    json=payload,
                    params=params,
                    timeout=_HTTP_TIMEOUT_S,
                )
            else:
                resp = requests.get(
                    url,
                    auth=(key_id, key_secret),
                    params=params,
                    timeout=_HTTP_TIMEOUT_S,
                )
            if not (200 <= resp.status_code < 300):
                logger.error("razorpay_api_failed", op=op_name, status=resp.status_code)
                raise RuntimeError(f"Razorpay {op_name} failed (HTTP {resp.status_code}).")
            data = resp.json()
            if not isinstance(data, dict):
                raise RuntimeError(f"Razorpay {op_name} returned an invalid response.")
            return data
        except requests.exceptions.Timeout as exc:
            logger.error("razorpay_api_timeout", op=op_name)
            raise RuntimeError("Payment gateway timed out. Please retry.") from exc
        except requests.exceptions.RequestException as exc:
            logger.error("razorpay_api_error", op=op_name, error=type(exc).__name__)
            raise RuntimeError("Payment gateway unavailable. Please retry.") from exc

    def verify_webhook(self, raw_body: bytes, signature_header: str) -> bool:
        return verify_razorpay_webhook(raw_body, signature_header)

    def verify_order_signature(self, server_order_id: str, payment_id: str, signature: str) -> bool:
        return verify_razorpay_order_signature(server_order_id, payment_id, signature)

    def verify_subscription_signature(self, payment_id: str, server_subscription_id: str, signature: str) -> bool:
        return verify_razorpay_subscription_signature(payment_id, server_subscription_id, signature)

    def create_order(self, sku: str, currency: str, owner_id: str) -> dict:
        item = BILLING_SKUS.get(sku)
        if not item:
            raise ValueError(f"Unknown SKU: {sku}.")
        if item["kind"] != "credits":
            raise ValueError(f"SKU '{sku}' is a subscription — use /api/v1/billing/subscriptions.")
        cur = str(currency or "INR").strip().upper()
        if cur not in {"INR", "USD"}:
            raise ValueError("Unsupported currency. Allowed: INR, USD.")
        key_id, _ = self._credentials()
        amount = item["amount_inr_paise"] if cur == "INR" else item["amount_usd_cents"]
        receipt = f"auto_{sku[:8]}_{owner_id[:8]}_{uuid.uuid4().hex[:8]}"[:40]
        data = self._request_json(
            "POST",
            RAZORPAY_ORDERS_URL,
            "order creation",
            payload={
                "amount": amount,
                "currency": cur,
                "receipt": receipt,
                "notes": {"owner_id": owner_id, "sku": sku},
            },
        )
        order_id = data.get("id")
        if not isinstance(order_id, str) or not order_id.strip():
            raise RuntimeError("Razorpay returned an invalid order response.")
        return {
            "provider": self.name,
            "checkout_type": "order",
            "order_id": order_id.strip(),
            "sku": sku,
            "amount": amount,
            "currency": cur,
            "key_id": key_id,  # Public Razorpay key ID (safe for Checkout modal)
            "label": item["label"],
        }

    def create_subscription(self, sku: str, currency: str, owner_id: str) -> dict:
        item = BILLING_SKUS.get(sku)
        if not item:
            raise ValueError(f"Unknown SKU: {sku}.")
        if item["kind"] != "subscription":
            raise ValueError(f"SKU '{sku}' is a one-time order — use /api/v1/billing/orders.")
        cur = str(currency or "INR").strip().upper()
        if cur not in {"INR", "USD"}:
            raise ValueError("Unsupported currency. Allowed: INR, USD.")
        key_id, _ = self._credentials()
        plan_id = get_razorpay_plan_id(sku, cur)
        if not plan_id:
            env_name = get_razorpay_plan_env_name(sku, cur)
            raise RuntimeError(
                f"Razorpay plan not configured ({env_name}). Run scripts/setup_razorpay_plans.py first."
            )
        amount = item["amount_inr_paise"] if cur == "INR" else item["amount_usd_cents"]
        data = self._request_json(
            "POST",
            RAZORPAY_SUBSCRIPTIONS_URL,
            "subscription creation",
            payload={
                "plan_id": plan_id,
                "total_count": int(item.get("razorpay_total_count", 120)),
                "quantity": 1,
                "customer_notify": True,
                "notes": {"owner_id": owner_id, "sku": sku},
            },
        )
        sub_id = data.get("id")
        if not isinstance(sub_id, str) or not sub_id.strip():
            raise RuntimeError("Razorpay returned an invalid subscription response.")
        return {
            "provider": self.name,
            "checkout_type": "subscription",
            "subscription_id": sub_id.strip(),
            "plan_id": plan_id,
            "sku": sku,
            "amount": amount,
            "currency": cur,
            "key_id": key_id,
            "label": item["label"],
        }

    def fetch_payment(self, payment_id: str) -> dict:
        pid = str(payment_id or "").strip()
        if not _SAFE_ID_RE.match(pid):
            raise ValueError("Invalid payment ID format.")
        return self._request_json("GET", f"{RAZORPAY_API_BASE}/payments/{pid}", "payment lookup")

    def fetch_subscription(self, subscription_id: str) -> dict:
        sid = str(subscription_id or "").strip()
        if not _SAFE_ID_RE.match(sid):
            raise ValueError("Invalid subscription ID format.")
        return self._request_json("GET", f"{RAZORPAY_SUBSCRIPTIONS_URL}/{sid}", "subscription lookup")

    def cancel_subscription(self, subscription_id: str, cancel_at_cycle_end: bool = True) -> dict:
        sid = str(subscription_id or "").strip()
        if not _SAFE_ID_RE.match(sid):
            raise ValueError("Invalid subscription ID format.")
        return self._request_json(
            "POST",
            f"{RAZORPAY_SUBSCRIPTIONS_URL}/{sid}/cancel",
            "subscription cancellation",
            payload={"cancel_at_cycle_end": 1 if cancel_at_cycle_end else 0},
        )

    def ensure_plan(self, sku: str, currency: str) -> str:
        """Idempotently find or create a Razorpay Plan matching BILLING_SKUS (CLI setup only)."""
        item = BILLING_SKUS.get(sku)
        if not item or item["kind"] != "subscription":
            raise ValueError(f"SKU '{sku}' is not a subscription SKU.")
        cur = str(currency or "INR").strip().upper()
        if cur not in {"INR", "USD"}:
            raise ValueError("Unsupported currency. Allowed: INR, USD.")
        amount = item["amount_inr_paise"] if cur == "INR" else item["amount_usd_cents"]
        period = item["razorpay_period"]
        interval = int(item.get("razorpay_interval", 1))
        plan_name = f"Autolysis {item['label']} ({cur})"

        existing = self._request_json("GET", RAZORPAY_PLANS_URL, "plan list", params={"count": 100})
        for p in existing.get("items") or []:
            it = p.get("item") or {}
            if (
                p.get("period") == period
                and int(p.get("interval") or 0) == interval
                and int(it.get("amount") or -1) == amount
                and str(it.get("currency") or "").upper() == cur
                and str(it.get("name") or "") == plan_name
            ):
                return str(p["id"])

        created = self._request_json(
            "POST",
            RAZORPAY_PLANS_URL,
            "plan creation",
            payload={
                "period": period,
                "interval": interval,
                "item": {
                    "name": plan_name,
                    "amount": amount,
                    "currency": cur,
                    "description": f"Autolysis {item['label']} plan ({cur})",
                },
                "notes": {"sku": sku, "currency": cur},
            },
        )
        pid = created.get("id")
        if not isinstance(pid, str) or not pid.strip():
            raise RuntimeError(f"Failed to create Razorpay plan for {sku} ({cur}).")
        return pid.strip()
