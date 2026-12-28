"""
services/connectors/stripe_ro.py — Autolysis v2 (Phase 5)
Read-only Stripe REST connector restricted to GET on an allowlist of resources.
"""

from __future__ import annotations

import polars as pl
import requests

from services.connectors.base import (
    CONNECTOR_TIMEOUT_SECONDS,
    require_connectors_enabled,
    validate_https_url,
)

ALLOWED_STRIPE_RESOURCES = frozenset({
    "charges",
    "invoices",
    "subscriptions",
    "customers",
    "balance_transactions",
})
_STRIPE_HOST = {"api.stripe.com"}


def fetch_stripe_resource(
    api_key: str,
    resource: str,
    limit: int = 100,
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    resolve_dns: bool = True,
) -> pl.DataFrame:
    """Read-only GET against Stripe's official HTTPS API using a restricted key."""
    require_connectors_enabled()
    clean_res = (resource or "").strip().lower()
    if clean_res not in ALLOWED_STRIPE_RESOURCES:
        raise ValueError(f"Unsupported Stripe resource '{clean_res}'.")
    key = (api_key or "").strip()
    if not key.startswith(("rk_", "sk_")):
        raise ValueError("Invalid Stripe API key format.")
    cap = max(1, min(int(limit), 100))
    url = validate_https_url(
        f"https://api.stripe.com/v1/{clean_res}",
        allowed_hosts=_STRIPE_HOST,
        resolve_dns=resolve_dns,
    )
    resp = requests.get(
        url,
        headers={"Authorization": f"Bearer {key}"},
        params={"limit": cap},
        timeout=min(int(timeout_seconds), 15),
        allow_redirects=False,
    )
    resp.raise_for_status()
    payload = resp.json()
    records = payload.get("data") if isinstance(payload, dict) else []
    if not records:
        return pl.DataFrame()
    flat = []
    for item in records:
        if isinstance(item, dict):
            flat.append({k: (str(v) if isinstance(v, (dict, list)) else v) for k, v in item.items()})
    return pl.DataFrame(flat)
