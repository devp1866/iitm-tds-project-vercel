"""
services/connectors/google_sheets.py — Autolysis v2 (Phase 5)
Read-only Google Sheets CSV export connector with strict host allowlist & timeout.
"""

from __future__ import annotations

import io
import re

import polars as pl
import requests

from services.connectors.base import (
    CONNECTOR_TIMEOUT_SECONDS,
    MAX_CONNECTOR_ROWS,
    require_connectors_enabled,
    validate_https_url,
)

_SHEET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,128}$")
_ALLOWED_SHEETS_HOSTS = {"docs.google.com"}


def build_sheets_csv_url(sheet_id: str, gid: str = "0") -> str:
    clean_id = (sheet_id or "").strip()
    if not _SHEET_ID_RE.match(clean_id):
        raise ValueError("Invalid Google Sheet ID format.")
    clean_gid = (str(gid or "0")).strip()
    if not clean_gid.isdigit():
        raise ValueError("Google Sheet gid must be numeric.")
    return f"https://docs.google.com/spreadsheets/d/{clean_id}/export?format=csv&gid={clean_gid}"


def fetch_google_sheet_csv(
    sheet_id: str,
    gid: str = "0",
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    max_rows: int = MAX_CONNECTOR_ROWS,
    resolve_dns: bool = True,
) -> pl.DataFrame:
    """Fetch a published/shared Google Sheet as CSV without following unsafe redirects."""
    require_connectors_enabled()
    url = validate_https_url(
        build_sheets_csv_url(sheet_id, gid),
        allowed_hosts=_ALLOWED_SHEETS_HOSTS,
        resolve_dns=resolve_dns,
    )
    resp = requests.get(
        url,
        timeout=min(int(timeout_seconds), 15),
        allow_redirects=False,
    )
    resp.raise_for_status()
    return pl.read_csv(io.BytesIO(resp.content), n_rows=min(int(max_rows), MAX_CONNECTOR_ROWS), ignore_errors=True)
