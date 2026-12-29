"""
services/connectors/google_sheets.py — Autolysis v2 (Phase 5)
Read-only Google Sheets CSV export connector with strict host allowlist & timeout.
"""

from __future__ import annotations

import io
import re

from urllib.parse import urljoin, urlparse

import polars as pl
import requests

from services.connectors.base import (
    CONNECTOR_TIMEOUT_SECONDS,
    MAX_CONNECTOR_ROWS,
    require_connectors_enabled,
    validate_https_url,
    validate_safe_host,
)

_SHEET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,128}$")
_ALLOWED_SHEETS_HOSTS = {"docs.google.com"}
_MAX_REDIRECTS = 2
_MAX_RESPONSE_BYTES = 20 * 1024 * 1024


def _is_allowed_sheets_redirect(url: str, resolve_dns: bool) -> bool:
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or parsed.username or parsed.password:
        return False
    host = (parsed.hostname or "").lower()
    if host != "docs.google.com" and not host.endswith(".googleusercontent.com"):
        return False
    validate_safe_host(host, resolve_dns=resolve_dns)
    return True


def _read_capped_bytes(resp: requests.Response, max_bytes: int = _MAX_RESPONSE_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_content(chunk_size=65_536):
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"Google Sheets export exceeds {max_bytes // (1024 * 1024)} MB safety limit.")
        chunks.append(chunk)
    return b"".join(chunks)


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
    """Fetch a published/shared Google Sheet as CSV with validated redirects and size cap."""
    require_connectors_enabled()
    url = validate_https_url(
        build_sheets_csv_url(sheet_id, gid),
        allowed_hosts=_ALLOWED_SHEETS_HOSTS,
        resolve_dns=resolve_dns,
    )
    timeout = min(int(timeout_seconds), 15)
    for _ in range(_MAX_REDIRECTS + 1):
        with requests.get(url, timeout=timeout, allow_redirects=False, stream=True) as resp:
            if resp.status_code in {301, 302, 303, 307, 308}:
                loc = resp.headers.get("Location", "")
                next_url = urljoin(url, loc)
                if not loc or not _is_allowed_sheets_redirect(next_url, resolve_dns=resolve_dns):
                    raise ValueError("Blocked unsafe redirect from Google Sheets export.")
                url = next_url
                continue
            resp.raise_for_status()
            body = _read_capped_bytes(resp)
            return pl.read_csv(io.BytesIO(body), n_rows=min(int(max_rows), MAX_CONNECTOR_ROWS), ignore_errors=True)
    raise ValueError("Too many redirects while fetching Google Sheet.")
