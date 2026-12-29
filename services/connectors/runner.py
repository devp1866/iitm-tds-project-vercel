"""
services/connectors/runner.py — Orchestration helpers for Connector Test, Preview & Analyze
Separates connector execution from Flask routes so test/preview/snapshot logic stays unit-testable.
"""

from __future__ import annotations

import os
import re
import time

import polars as pl

from services.connectors.base import (
    CONNECTOR_TIMEOUT_SECONDS,
    get_max_connector_rows,
    require_connectors_enabled,
)
from services.connectors.google_sheets import (
    download_google_sheet_csv_to_file,
    fetch_google_sheet_csv,
    parse_sheet_id_and_gid,
    test_google_sheet_csv,
)
from services.connectors.postgres_ro import (
    fetch_readonly_postgres_with_warnings,
    test_readonly_postgres,
)
from services.connectors.stripe_ro import (
    fetch_stripe_resource_with_warnings,
    test_stripe_resource,
)


def _safe_label_slug(label: str, fallback: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (label or "").strip()).strip("_")[:48]
    return slug or fallback


def _extract_pg_sql(meta: dict) -> str:
    sql = str(meta.get("sql") or meta.get("sql_preview") or "").strip()
    if not sql:
        raise ValueError("Postgres connector has no saved read-only SQL query.")
    return sql


def _extract_stripe_resource(meta: dict) -> str:
    return str(meta.get("resource") or "charges").strip().lower()


def _extract_sheets_gid(meta: dict) -> str:
    raw = str(meta.get("gid") or "0").strip()
    return raw if raw.isdigit() else "0"


def run_connector_test(connector: dict, secret: str, timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS) -> dict:
    """Run a lightweight connectivity check without returning or persisting raw rows."""
    require_connectors_enabled()
    kind = connector.get("kind", "")
    meta = connector.get("config_meta") or {}
    t0 = time.monotonic()
    if kind == "google_sheets":
        sheet_id, gid = parse_sheet_id_and_gid(secret, _extract_sheets_gid(meta))
        res = test_google_sheet_csv(sheet_id, gid=gid, timeout_seconds=timeout_seconds)
    elif kind == "postgres_ro":
        sql = str(meta.get("sql") or meta.get("sql_preview") or "").strip() or None
        res = test_readonly_postgres(secret, query=sql, timeout_seconds=timeout_seconds)
    elif kind == "stripe_ro":
        res = test_stripe_resource(secret, _extract_stripe_resource(meta), timeout_seconds=timeout_seconds)
    else:
        raise ValueError(f"Unsupported connector kind: {kind!r}.")
    latency_ms = max(0, int((time.monotonic() - t0) * 1000))
    return {
        "ok": bool(res.get("ok")),
        "status": "ok" if res.get("ok") else "error",
        "warnings": list(res.get("warnings") or []),
        "message": str(res.get("message") or "Connection verified."),
        "latency_ms": latency_ms,
    }


def run_connector_preview(
    connector: dict,
    secret: str,
    max_rows: int = 50,
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
) -> dict:
    """Fetch up to `max_rows` (<=50) and return SCHEMA ONLY — zero raw data rows."""
    require_connectors_enabled()
    cap = max(1, min(int(max_rows), 50))
    kind = connector.get("kind", "")
    meta = connector.get("config_meta") or {}
    warnings: list[str] = []
    t0 = time.monotonic()
    if kind == "google_sheets":
        sheet_id, gid = parse_sheet_id_and_gid(secret, _extract_sheets_gid(meta))
        df = fetch_google_sheet_csv(sheet_id, gid=gid, max_rows=cap, timeout_seconds=timeout_seconds)
        warnings.append("Link-shared CSV only (not private OAuth).")
    elif kind == "postgres_ro":
        df, warnings = fetch_readonly_postgres_with_warnings(
            secret, _extract_pg_sql(meta), max_rows=cap, timeout_seconds=timeout_seconds
        )
    elif kind == "stripe_ro":
        df, warnings = fetch_stripe_resource_with_warnings(
            secret, _extract_stripe_resource(meta), limit=cap, timeout_seconds=timeout_seconds
        )
    else:
        raise ValueError(f"Unsupported connector kind: {kind!r}.")
    latency_ms = max(0, int((time.monotonic() - t0) * 1000))
    columns = [
        {
            "name": name,
            "dtype": str(df.schema[name]),
            "null_count": int(df[name].null_count()),
        }
        for name in df.columns
    ]
    return {
        "kind": kind,
        "columns": columns,
        "row_count_sampled": int(df.height),
        "warnings": warnings,
        "latency_ms": latency_ms,
        "raw_rows_returned": False,
    }


def write_connector_snapshot(
    connector: dict,
    secret: str,
    upload_folder: str,
    job_id: str,
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
) -> tuple[str, str, str, list[str]]:
    """Write a bounded snapshot file in `upload_folder` and return `(file_path, filename, ext, warnings)`."""
    require_connectors_enabled()
    os.makedirs(upload_folder, exist_ok=True)
    kind = connector.get("kind", "")
    meta = connector.get("config_meta") or {}
    slug = _safe_label_slug(connector.get("label", ""), kind or "connector")
    max_rows = get_max_connector_rows()

    if kind == "google_sheets":
        sheet_id, gid = parse_sheet_id_and_gid(secret, _extract_sheets_gid(meta))
        file_path = os.path.join(upload_folder, f"{job_id}.csv")
        download_google_sheet_csv_to_file(
            sheet_id=sheet_id, dest_path=file_path, gid=gid, timeout_seconds=timeout_seconds
        )
        return file_path, f"{slug}.csv", "csv", ["Link-shared CSV only (not private OAuth)."]

    if kind == "postgres_ro":
        df, warnings = fetch_readonly_postgres_with_warnings(
            secret, _extract_pg_sql(meta), max_rows=max_rows, timeout_seconds=timeout_seconds
        )
    elif kind == "stripe_ro":
        df, warnings = fetch_stripe_resource_with_warnings(
            secret, _extract_stripe_resource(meta), limit=min(max_rows, 1000), timeout_seconds=timeout_seconds
        )
    else:
        raise ValueError(f"Unsupported connector kind: {kind!r}.")

    file_path = os.path.join(upload_folder, f"{job_id}.parquet")
    try:
        df.write_parquet(file_path)
    except Exception:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        raise
    return file_path, f"{slug}.parquet", "parquet", warnings
