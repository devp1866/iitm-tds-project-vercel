"""
services/connectors/stripe_ro.py — Autolysis v2 (Phase 5)
Read-only Stripe REST connector restricted to GET on an allowlist of resources.
"""

from __future__ import annotations

import json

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
_MAX_STRIPE_BYTES = 10 * 1024 * 1024


def fetch_stripe_resource(
    api_key: str,
    resource: str,
    limit: int = 100,
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    resolve_dns: bool = True,
) -> pl.DataFrame:
    """Read-only GET against Stripe's official HTTPS API using a restricted (rk_) key."""
    require_connectors_enabled()
    clean_res = (resource or "").strip().lower()
    if clean_res not in ALLOWED_STRIPE_RESOURCES:
        raise ValueError(f"Unsupported Stripe resource '{clean_res}'.")
    key = (api_key or "").strip()
    if not key.startswith("rk_"):
        raise ValueError("Stripe connector requires a restricted read-only key (rk_...).")
    cap = max(1, min(int(limit), 100))
    url = validate_https_url(
        f"https://api.stripe.com/v1/{clean_res}",
        allowed_hosts=_STRIPE_HOST,
        resolve_dns=resolve_dns,
    )
    with requests.get(
        url,
        headers={"Authorization": f"Bearer {key}"},
        params={"limit": cap},
        timeout=min(int(timeout_seconds), 15),
        allow_redirects=False,
        stream=True,
    ) as resp:
        resp.raise_for_status()
        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65_536):
            if not chunk:
                continue
            total += len(chunk)
            if total > _MAX_STRIPE_BYTES:
                raise ValueError("Stripe response exceeds safety byte limit.")
            chunks.append(chunk)
    payload = json.loads(b"".join(chunks).decode("utf-8"))
    records = payload.get("data") if isinstance(payload, dict) else []
    if not records:
        return pl.DataFrame()
    flat = []
    for item in records:
        if isinstance(item, dict):
            flat.append({k: (str(v) if isinstance(v, (dict, list)) else v) for k, v in item.items()})
    return pl.DataFrame(flat, infer_schema_length=None)
