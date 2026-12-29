"""
services/connectors/postgres_ro.py — Hardened Read-Only PostgreSQL Connector
Enforces SSRF host pin, TLS sslmode allowlist, read-only transaction, 10s statement timeout,
batched fetchmany(1000) columnar DataFrame construction (512 MB RAM safe), and security warnings.
"""

from __future__ import annotations

from urllib.parse import parse_qs, unquote, urlparse

import polars as pl
import psycopg

from services.connectors.base import (
    CONNECTOR_TIMEOUT_SECONDS,
    get_max_connector_bytes,
    get_max_connector_rows,
    require_connectors_enabled,
    validate_safe_host,
)
from services.sql_validator import validate_readonly_sql

_ALLOWED_SSLMODES = frozenset({"require", "verify-ca", "verify-full"})
_FETCH_BATCH_SIZE = 1000


def _parse_and_validate_pg(
    dsn: str,
    timeout_seconds: int,
    resolve_dns: bool,
) -> tuple[dict, str, list[str]]:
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
    timeout_ms = max(1000, min(int(timeout_seconds), 30) * 1000)
    warnings: list[str] = []
    if sslmode == "require":
        warnings.append("Using sslmode=require; prefer sslmode=verify-full to verify the server certificate.")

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
    return conn_kwargs, sslmode, warnings


def _check_superuser_warning(cur, warnings: list[str]) -> None:
    try:
        cur.execute("SELECT current_setting('is_superuser')")
        row = cur.fetchone()
        if row and str(row[0]).lower() == "on":
            warnings.append("Connected role has superuser privileges. Use a dedicated least-privilege read-only role.")
    except Exception:
        pass


def fetch_readonly_postgres_with_warnings(
    dsn: str,
    query: str,
    max_rows: int | None = None,
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    resolve_dns: bool = True,
) -> tuple[pl.DataFrame, list[str]]:
    """Execute one validated read-only SELECT/WITH query using batched columnar reads."""
    require_connectors_enabled()
    conn_kwargs, _sslmode, warnings = _parse_and_validate_pg(dsn, timeout_seconds, resolve_dns)
    safe_sql = validate_readonly_sql(query)
    eff_max_rows = min(int(max_rows), get_max_connector_rows()) if max_rows is not None else get_max_connector_rows()
    row_cap = max(1, eff_max_rows)
    byte_cap = get_max_connector_bytes()
    timeout_ms = max(1000, min(int(timeout_seconds), 30) * 1000)

    with psycopg.connect(**conn_kwargs) as conn:
        with conn.cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute(f"SET LOCAL statement_timeout = {timeout_ms}")
            _check_superuser_warning(cur, warnings)
            cur.execute(safe_sql)
            if not cur.description:
                raise ValueError("Query did not return tabular rows.")
            col_names = [desc.name for desc in cur.description]
            cols_data: list[list] = [[] for _ in col_names]
            fetched = 0
            approx_bytes = 0
            while fetched < row_cap:
                batch_limit = min(_FETCH_BATCH_SIZE, row_cap - fetched)
                batch = cur.fetchmany(batch_limit)
                if not batch:
                    break
                for row in batch:
                    for idx, val in enumerate(row):
                        cols_data[idx].append(val)
                        if val is not None:
                            approx_bytes += len(val) if isinstance(val, (bytes, bytearray)) else len(str(val))
                    fetched += 1
                    if approx_bytes > byte_cap:
                        warnings.append(
                            f"Snapshot truncated at ~{max(1, byte_cap // (1024 * 1024))} MB memory safety cap."
                        )
                        fetched = row_cap
                        break
    if not cols_data or not cols_data[0]:
        return pl.DataFrame({c: [] for c in col_names}), warnings
    df = pl.DataFrame(
        {name: vals for name, vals in zip(col_names, cols_data)},
        orient="col",
        strict=False,
    )
    return df, warnings


def test_readonly_postgres(
    dsn: str,
    query: str | None = None,
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    resolve_dns: bool = True,
) -> dict:
    """Lightweight read-only connectivity probe (SELECT 1 + optional zero-row SQL check)."""
    require_connectors_enabled()
    conn_kwargs, _sslmode, warnings = _parse_and_validate_pg(dsn, timeout_seconds, resolve_dns)
    timeout_ms = max(1000, min(int(timeout_seconds), 10) * 1000)
    safe_sql = validate_readonly_sql(query) if (query or "").strip() else None

    with psycopg.connect(**conn_kwargs) as conn:
        with conn.cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute(f"SET LOCAL statement_timeout = {timeout_ms}")
            cur.execute("SELECT 1")
            _check_superuser_warning(cur, warnings)
            if safe_sql:
                cur.execute(f"SELECT * FROM ({safe_sql}) AS _autolysis_probe LIMIT 0")
                col_count = len(cur.description or [])
                return {
                    "ok": True,
                    "warnings": warnings,
                    "message": f"Connected read-only; query validated ({col_count} columns).",
                }
    return {
        "ok": True,
        "warnings": warnings,
        "message": "Connected read-only (SELECT 1 succeeded).",
    }


def fetch_readonly_postgres(
    dsn: str,
    query: str,
    max_rows: int | None = None,
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    resolve_dns: bool = True,
) -> pl.DataFrame:
    """Execute one validated read-only SELECT/WITH query against an external Postgres DB."""
    df, _warnings = fetch_readonly_postgres_with_warnings(
        dsn=dsn,
        query=query,
        max_rows=max_rows,
        timeout_seconds=timeout_seconds,
        resolve_dns=resolve_dns,
    )
    return df
