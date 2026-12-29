"""
services/billing/base.py — Autolysis Billing Catalog & Provider Protocol
Authoritative server-side SKU catalog & Razorpay Plan ID env mapping.

Never trust prices, credit counts, plan tiers, or order/subscription IDs sent by the browser.
"""

from __future__ import annotations

import os
from typing import Protocol


# Authoritative smallest-currency-unit amounts (paise for INR, cents for USD).
# Re-verify final GST/pricing before flipping BILLING_ENABLED=true in production.
BILLING_SKUS: dict[str, dict] = {
    "report_pack": {
        "sku": "report_pack",
        "kind": "credits",
        "credits": 5,
        "plan_tier": "report_pack",
        "amount_inr_paise": 49900,   # ₹499 one-time
        "amount_usd_cents": 800,     # $8 one-time
        "label": "Report Pack Pass (5 Verified Reports)",
        "unbranded_exports": True,
        "retention_days": 30,
    },
    "pro_monthly": {
        "sku": "pro_monthly",
        "kind": "subscription",
        "plan_tier": "pro",
        "interval": "monthly",
        "razorpay_period": "monthly",
        "razorpay_interval": 1,
        "razorpay_total_count": 120,
        "amount_inr_paise": 69900,   # ₹699/mo
        "amount_usd_cents": 900,     # $9/mo
        "label": "Pro Monthly",
        "unbranded_exports": True,
        "retention_days": 90,
    },
    "pro_annual": {
        "sku": "pro_annual",
        "kind": "subscription",
        "plan_tier": "pro",
        "interval": "annual",
        "razorpay_period": "yearly",
        "razorpay_interval": 1,
        "razorpay_total_count": 10,
        "amount_inr_paise": 598800,  # ₹499/mo x 12
        "amount_usd_cents": 8400,    # $7/mo x 12
        "label": "Pro Annual",
        "unbranded_exports": True,
        "retention_days": 90,
    },
    "team_monthly": {
        "sku": "team_monthly",
        "kind": "subscription",
        "plan_tier": "team",
        "interval": "monthly",
        "razorpay_period": "monthly",
        "razorpay_interval": 1,
        "razorpay_total_count": 120,
        "amount_inr_paise": 319900,  # ₹3,199/mo (5 seats flat)
        "amount_usd_cents": 3900,    # $39/mo (5 seats flat)
        "label": "Team Monthly (5 seats flat)",
        "unbranded_exports": True,
        "retention_days": 365,
    },
    "team_annual": {
        "sku": "team_annual",
        "kind": "subscription",
        "plan_tier": "team",
        "interval": "annual",
        "razorpay_period": "yearly",
        "razorpay_interval": 1,
        "razorpay_total_count": 10,
        "amount_inr_paise": 2998800, # ₹2,499/mo x 12
        "amount_usd_cents": 34800,   # $29/mo x 12
        "label": "Team Annual (5 seats flat)",
        "unbranded_exports": True,
        "retention_days": 365,
    },
}


def billing_enabled() -> bool:
    return os.getenv("BILLING_ENABLED", "false").strip().lower() == "true"


def get_razorpay_plan_env_name(sku: str, currency: str) -> str:
    return f"RAZORPAY_PLAN_{sku.strip().upper()}_{currency.strip().upper()}"


def get_razorpay_plan_id(sku: str, currency: str) -> str:
    return os.getenv(get_razorpay_plan_env_name(sku, currency), "").strip()


def billing_public_catalog() -> dict[str, dict]:
    """Return safe public SKU pricing & readiness metadata (no secrets)."""
    out: dict[str, dict] = {}
    for sku, item in BILLING_SKUS.items():
        if item["kind"] == "credits":
            configured = {"INR": True, "USD": True}
        else:
            configured = {
                "INR": bool(get_razorpay_plan_id(sku, "INR")),
                "USD": bool(get_razorpay_plan_id(sku, "USD")),
            }
        out[sku] = {
            "sku": sku,
            "kind": item["kind"],
            "label": item["label"],
            "plan_tier": item["plan_tier"],
            "interval": item.get("interval"),
            "amount_inr_paise": item["amount_inr_paise"],
            "amount_usd_cents": item["amount_usd_cents"],
            "credits": item.get("credits", 0),
            "configured": configured,
        }
    return out


class BillingProvider(Protocol):
    """Interface for Razorpay (default), Stripe, or LemonSqueezy adapters."""

    name: str

    def create_order(self, sku: str, currency: str, owner_id: str) -> dict: ...

    def create_subscription(self, sku: str, currency: str, owner_id: str) -> dict: ...

    def verify_order_signature(self, server_order_id: str, payment_id: str, signature: str) -> bool: ...

    def verify_subscription_signature(self, payment_id: str, server_subscription_id: str, signature: str) -> bool: ...

    def fetch_payment(self, payment_id: str) -> dict: ...

    def fetch_subscription(self, subscription_id: str) -> dict: ...

    def cancel_subscription(self, subscription_id: str, cancel_at_cycle_end: bool = True) -> dict: ...

    def verify_webhook(self, raw_body: bytes, signature_header: str) -> bool: ...
