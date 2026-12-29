"""
services/billing/razorpay_provider.py — Autolysis v3 (Phase 4)
Zero-SDK Razorpay REST adapter using stdlib HMAC-SHA256 + `requests` (10s timeout).

Security invariants:
  - Server-side SKU lookup ONLY (never trusts client amounts).
  - Constant-time HMAC-SHA256 verification on raw webhook body bytes.
  - Never logs API secrets, webhook secrets, or card details.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import uuid
import requests
import structlog

from services.billing.base import BILLING_SKUS

logger = structlog.get_logger()

RAZORPAY_ORDERS_URL = "https://api.razorpay.com/v1/orders"
_HTTP_TIMEOUT_S = 10


def verify_razorpay_webhook(raw_body: bytes, signature_header: str) -> bool:
    """Verify Razorpay X-Razorpay-Signature using constant-time HMAC-SHA256."""
    secret = os.getenv("RAZORPAY_WEBHOOK_SECRET", "").strip()
    provided = (signature_header or "").strip()
    if not secret or not provided:
        return False
    expected = hmac.new(secret.encode("utf-8"), raw_body or b"", hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, provided)


class RazorpayProvider:
    name = "razorpay"

    def verify_webhook(self, raw_body: bytes, signature_header: str) -> bool:
        return verify_razorpay_webhook(raw_body, signature_header)

    def create_order(self, sku: str, currency: str, owner_id: str) -> dict:
        item = BILLING_SKUS.get(sku)
        if not item:
            raise ValueError(f"Unknown SKU: {sku}.")
        cur = str(currency or "INR").strip().upper()
        if cur not in {"INR", "USD"}:
            raise ValueError("Unsupported currency. Allowed: INR, USD.")

        key_id = os.getenv("RAZORPAY_KEY_ID", "").strip()
        key_secret = os.getenv("RAZORPAY_KEY_SECRET", "").strip()
        if not (key_id and key_secret):
            raise RuntimeError("RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET are not configured.")

        amount = item["amount_inr_paise"] if cur == "INR" else item["amount_usd_cents"]
        # Unique receipt (<= 40 chars) avoids collisions on repeat orders for the same SKU.
        receipt = f"auto_{sku[:8]}_{owner_id[:8]}_{uuid.uuid4().hex[:8]}"[:40]
        payload = {
            "amount": amount,
            "currency": cur,
            "receipt": receipt,
            "notes": {"owner_id": owner_id, "sku": sku},
        }
        try:
            resp = requests.post(
                RAZORPAY_ORDERS_URL,
                auth=(key_id, key_secret),
                json=payload,
                timeout=_HTTP_TIMEOUT_S,
            )
            if not (200 <= resp.status_code < 300):
                logger.error("razorpay_order_failed", status=resp.status_code, sku=sku)
                raise RuntimeError(f"Razorpay order creation failed (HTTP {resp.status_code}).")
            data = resp.json()
            order_id = data.get("id") if isinstance(data, dict) else None
            if not isinstance(order_id, str) or not order_id.strip():
                raise RuntimeError("Razorpay returned an invalid order response.")
            return {
                "provider": self.name,
                "order_id": order_id.strip(),
                "sku": sku,
                "amount": amount,
                "currency": cur,
                "key_id": key_id,  # Public Razorpay key ID (safe for Checkout modal)
                "label": item["label"],
            }
        except requests.exceptions.Timeout as exc:
            logger.error("razorpay_order_timeout", sku=sku)
            raise RuntimeError("Payment gateway timed out. Please retry.") from exc
        except (requests.exceptions.RequestException, ValueError) as exc:
            logger.error("razorpay_order_error", sku=sku, error=str(exc)[:120])
            raise RuntimeError("Payment gateway unavailable. Please retry.") from exc
