"""
services/billing/base.py — Autolysis v3 (Phase 4)
Authoritative server-side SKU catalog & provider protocol.

Never trust prices, credit counts, or plan tiers sent by the browser.
"""

from __future__ import annotations

import os
from typing import Protocol


# Authoritative smallest-currency-unit amounts (paise for INR, cents for USD).
# Re-verify final GST/pricing before flipping BILLING_ENABLED=true.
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
        "amount_inr_paise": 2998800, # ₹2,499/mo x 12
        "amount_usd_cents": 34800,   # $29/mo x 12
        "label": "Team Annual (5 seats flat)",
        "unbranded_exports": True,
        "retention_days": 365,
    },
}


def billing_enabled() -> bool:
    return os.getenv("BILLING_ENABLED", "false").strip().lower() == "true"


class BillingProvider(Protocol):
    """Interface for Razorpay (default), Stripe, or LemonSqueezy adapters."""

    name: str

    def create_order(self, sku: str, currency: str, owner_id: str) -> dict: ...

    def verify_webhook(self, raw_body: bytes, signature_header: str) -> bool: ...
