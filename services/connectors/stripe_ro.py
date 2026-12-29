"""
services/connectors/stripe_ro.py — Hardened Read-Only Stripe REST Connector
Restricted GET on allowlisted resources using `rk_` keys, PinnedHTTPSAdapter,
bounded cursor pagination (max 10 pages / 1000 objects / byte cap), and JSON serialization.
"""

from __future__ import annotations

import json

import polars as pl

from services.connectors.base import (
    CONNECTOR_TIMEOUT_SECONDS,
    get_max_connector_bytes,
    make_pinned_https_session,
    require_connectors_enabled,
    validate_https_url_with_ips,
)

ALLOWED_STRIPE_RESOURCES = frozenset({
    "charges",
    "invoices",
    "subscriptions",
    "customers",
    "balance_transactions",
})
_STRIPE_HOST = {"api.stripe.com"}
_MAX_STRIPE_PAGES = 10
_MAX_STRIPE_OBJECTS = 1000


def _validate_stripe_inputs(api_key: str, resource: str) -> tuple[str, str]:
    clean_res = (resource or "").strip().lower()
    if clean_res not in ALLOWED_STRIPE_RESOURCES:
        raise ValueError(f"Unsupported Stripe resource '{clean_res}'.")
    key = (api_key or "").strip()
    if not key.startswith("rk_"):
        raise ValueError("Stripe connector requires a restricted read-only key (rk_...).")
    return key, clean_res


def _read_capped_json(resp, byte_budget: int) -> tuple[dict, int]:
    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_content(chunk_size=65_536):
        if not chunk:
            continue
        total += len(chunk)
        if total > byte_budget:
            raise ValueError("Stripe response exceeds safety byte limit.")
        chunks.append(chunk)
    return json.loads(b"".join(chunks).decode("utf-8")), total


def fetch_stripe_resource_with_warnings(
    api_key: str,
    resource: str,
    limit: int = 1000,
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    resolve_dns: bool = True,
) -> tuple[pl.DataFrame, list[str]]:
    """Read-only paginated GET against Stripe's HTTPS API using a restricted (`rk_`) key."""
    require_connectors_enabled()
    key, clean_res = _validate_stripe_inputs(api_key, resource)
    obj_cap = max(1, min(int(limit), _MAX_STRIPE_OBJECTS))
    byte_cap = get_max_connector_bytes()
    timeout = min(int(timeout_seconds), 15)

    url, host, ips = validate_https_url_with_ips(
        f"https://api.stripe.com/v1/{clean_res}",
        allowed_hosts=_STRIPE_HOST,
        resolve_dns=resolve_dns,
    )
    warnings: list[str] = []
    all_records: list[dict] = []
    starting_after: str | None = None
    bytes_used = 0

    session = make_pinned_https_session(host, ips)
    try:
        for page_num in range(_MAX_STRIPE_PAGES):
            remaining = obj_cap - len(all_records)
            if remaining <= 0:
                break
            params: dict = {"limit": min(100, remaining)}
            if starting_after:
                params["starting_after"] = starting_after
            with session.get(
                url,
                headers={"Authorization": f"Bearer {key}"},
                params=params,
                timeout=timeout,
                allow_redirects=False,
                stream=True,
            ) as resp:
                resp.raise_for_status()
                payload, page_bytes = _read_capped_json(resp, max(1024, byte_cap - bytes_used))
                bytes_used += page_bytes
            records = payload.get("data") if isinstance(payload, dict) else []
            if not records:
                break
            for item in records:
                if isinstance(item, dict):
                    all_records.append(item)
            has_more = bool(payload.get("has_more")) if isinstance(payload, dict) else False
            last_id = all_records[-1].get("id") if all_records else None
            if not has_more or not last_id:
                break
            if page_num == _MAX_STRIPE_PAGES - 1:
                warnings.append(f"Stripe pagination stopped at {_MAX_STRIPE_PAGES} pages ({len(all_records)} objects).")
            starting_after = str(last_id)
    finally:
        session.close()

    if not all_records:
        return pl.DataFrame(), warnings
    flat = [
        {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in item.items()}
        for item in all_records
    ]
    return pl.DataFrame(flat, infer_schema_length=None), warnings


def test_stripe_resource(
    api_key: str,
    resource: str,
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    resolve_dns: bool = True,
) -> dict:
    """Lightweight GET probe (`limit=1`) confirming restricted key read access."""
    require_connectors_enabled()
    key, clean_res = _validate_stripe_inputs(api_key, resource)
    url, host, ips = validate_https_url_with_ips(
        f"https://api.stripe.com/v1/{clean_res}",
        allowed_hosts=_STRIPE_HOST,
        resolve_dns=resolve_dns,
    )
    session = make_pinned_https_session(host, ips)
    try:
        with session.get(
            url,
            headers={"Authorization": f"Bearer {key}"},
            params={"limit": 1},
            timeout=min(int(timeout_seconds), 10),
            allow_redirects=False,
            stream=True,
        ) as resp:
            resp.raise_for_status()
            payload, _ = _read_capped_json(resp, 512 * 1024)
            cnt = len(payload.get("data") or []) if isinstance(payload, dict) else 0
            return {
                "ok": True,
                "warnings": [],
                "message": f"Stripe read-only GET /{clean_res} succeeded ({cnt} object sampled).",
            }
    finally:
        session.close()


def fetch_stripe_resource(
    api_key: str,
    resource: str,
    limit: int = 100,
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    resolve_dns: bool = True,
) -> pl.DataFrame:
    """Read-only GET against Stripe's official HTTPS API using a restricted (`rk_`) key."""
    df, _warnings = fetch_stripe_resource_with_warnings(
        api_key=api_key,
        resource=resource,
        limit=limit,
        timeout_seconds=timeout_seconds,
        resolve_dns=resolve_dns,
    )
    return df
