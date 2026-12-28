"""
services/connectors/postgres_ro.py — Autolysis v2 (Phase 5)
Read-only PostgreSQL connector enforcing SSRF guard, read-only transaction,
10s statement timeout, and MAX_CONNECTOR_ROWS cap.
"""

from __future__ import annotations

from urllib.parse import urlparse

import polars as pl
import psycopg

from services.connectors.base import (
    CONNECTOR_TIMEOUT_SECONDS,
    MAX_CONNECTOR_ROWS,
    require_connectors_enabled,
    validate_safe_host,
)
from services.sql_validator import validate_readonly_sql


def fetch_readonly_postgres(
    dsn: str,
    query: str,
    max_rows: int = MAX_CONNECTOR_ROWS,
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    resolve_dns: bool = True,
) -> pl.DataFrame:
    """Execute one validated read-only SELECT/WITH query against an external Postgres DB."""
    require_connectors_enabled()
    parsed = urlparse((dsn or "").strip())
    if parsed.scheme.lower() not in {"postgres", "postgresql"}:
        raise ValueError("Postgres connector DSN must use postgres:// or postgresql://.")
    validate_safe_host(parsed.hostname or "", resolve_dns=resolve_dns)
    safe_sql = validate_readonly_sql(query)
    row_cap = max(1, min(int(max_rows), MAX_CONNECTOR_ROWS))
    timeout_ms = max(1000, min(int(timeout_seconds), 30) * 1000)

    with psycopg.connect(dsn, connect_timeout=min(int(timeout_seconds), 10)) as conn:
        with conn.cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute(f"SET LOCAL statement_timeout = {timeout_ms}")
            cur.execute(safe_sql)
            if not cur.description:
                raise ValueError("Query did not return tabular rows.")
            col_names = [desc.name for desc in cur.description]
            rows = cur.fetchmany(row_cap)
    if not rows:
        return pl.DataFrame({c: [] for c in col_names})
    return pl.DataFrame([dict(zip(col_names, r)) for r in rows])
