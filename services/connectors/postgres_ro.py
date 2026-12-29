"""
services/connectors/postgres_ro.py — Autolysis v2 (Phase 5)
Read-only PostgreSQL connector enforcing SSRF guard, read-only transaction,
10s statement timeout, and MAX_CONNECTOR_ROWS cap.
"""

from __future__ import annotations

from urllib.parse import parse_qs, unquote, urlparse

import polars as pl
import psycopg

from services.connectors.base import (
    CONNECTOR_TIMEOUT_SECONDS,
    MAX_CONNECTOR_ROWS,
    require_connectors_enabled,
    validate_safe_host,
)
from services.sql_validator import validate_readonly_sql

_ALLOWED_SSLMODES = frozenset({"require", "verify-ca", "verify-full"})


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
    if "," in (parsed.netloc or "") or not parsed.hostname:
        raise ValueError("Postgres connector requires a single valid hostname.")
    params = parse_qs(parsed.query or "", keep_blank_values=True)
    unexpected = set(params.keys()) - {"sslmode"}
    if unexpected:
        raise ValueError(f"Unsupported Postgres DSN query parameter(s): {', '.join(sorted(unexpected))}.")
    sslmode = (params.get("sslmode", ["require"])[0] or "require").strip().lower()
    if sslmode not in _ALLOWED_SSLMODES:
        raise ValueError(f"Postgres connector requires sslmode in {sorted(_ALLOWED_SSLMODES)}.")

    resolved_ips = validate_safe_host(parsed.hostname, resolve_dns=resolve_dns)
    safe_sql = validate_readonly_sql(query)
    row_cap = max(1, min(int(max_rows), MAX_CONNECTOR_ROWS))
    timeout_ms = max(1000, min(int(timeout_seconds), 30) * 1000)

    conn_kwargs: dict = {
        "host": parsed.hostname,
        "port": parsed.port or 5432,
        "dbname": unquote((parsed.path or "").lstrip("/")) or "postgres",
        "user": unquote(parsed.username or ""),
        "password": unquote(parsed.password or ""),
        "sslmode": sslmode,
        "connect_timeout": min(int(timeout_seconds), 10),
        "options": f"-c default_transaction_read_only=on -c statement_timeout={timeout_ms}",
    }
    if resolved_ips:
        conn_kwargs["hostaddr"] = resolved_ips[0]

    with psycopg.connect(**conn_kwargs) as conn:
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
