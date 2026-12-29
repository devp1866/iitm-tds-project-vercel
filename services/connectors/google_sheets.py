"""
services/connectors/google_sheets.py — Hardened Read-Only Google Sheets CSV Connector
Link-shared CSV export ONLY (not private OAuth2).
Uses PinnedHTTPSAdapter (DNS-rebinding protection), manual redirect validation,
strict CSV Content-Type + HTML rejection, and temp-file streaming (512 MB RAM safe).
"""

from __future__ import annotations

import os
import re
import tempfile
from urllib.parse import parse_qs, urljoin, urlparse

import polars as pl

from services.connectors.base import (
    CONNECTOR_TIMEOUT_SECONDS,
    get_max_connector_bytes,
    get_max_connector_rows,
    make_pinned_https_session,
    require_connectors_enabled,
    validate_https_url_with_ips,
    validate_safe_host,
)

_SHEET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,128}$")
_SHEET_URL_ID_RE = re.compile(r"/spreadsheets/d/([A-Za-z0-9_-]{10,128})")
_ALLOWED_SHEETS_HOSTS = {"docs.google.com"}
_ALLOWED_CSV_TYPES = {"text/csv", "application/csv", "text/plain"}
_MAX_REDIRECTS = 2


def parse_sheet_id_and_gid(credential: str, gid_hint: str = "0") -> tuple[str, str]:
    """Extract `(sheet_id, gid)` from a Google Sheets URL or bare spreadsheet ID."""
    raw = (credential or "").strip()
    gid = (str(gid_hint or "0")).strip()
    if raw.startswith(("http://", "https://")):
        parsed = urlparse(raw)
        if parsed.scheme.lower() != "https" or (parsed.hostname or "").lower() not in {"docs.google.com", "sheets.googleapis.com"}:
            raise ValueError("Google Sheets URL must use https://docs.google.com/spreadsheets/d/...")
        m = _SHEET_URL_ID_RE.search(parsed.path or "")
        if not m:
            raise ValueError("Could not find spreadsheet ID in Google Sheets URL.")
        sheet_id = m.group(1)
        qs_gid = (parse_qs(parsed.query).get("gid") or [""])[0].strip()
        if not qs_gid and parsed.fragment and "gid=" in parsed.fragment:
            frag_gid = (parse_qs(parsed.fragment).get("gid") or [""])[0].strip()
            qs_gid = frag_gid
        if qs_gid:
            gid = qs_gid
    else:
        sheet_id = raw
    if not _SHEET_ID_RE.match(sheet_id):
        raise ValueError("Invalid Google Sheet ID format.")
    if not gid.isdigit():
        gid = "0"
    return sheet_id, gid


def _validate_sheets_redirect_with_ips(url: str, resolve_dns: bool) -> tuple[str, list[str]]:
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or parsed.username or parsed.password:
        raise ValueError("Blocked unsafe redirect from Google Sheets export.")
    host = (parsed.hostname or "").lower()
    if host != "docs.google.com" and not host.endswith(".googleusercontent.com"):
        raise ValueError("Blocked unsafe redirect host from Google Sheets export.")
    ips = validate_safe_host(host, resolve_dns=resolve_dns)
    return host, ips


def _check_csv_content_type(content_type: str) -> None:
    mime = (content_type or "").split(";", 1)[0].strip().lower()
    if mime and mime not in _ALLOWED_CSV_TYPES:
        if mime == "text/html":
            raise ValueError(
                "Google Sheet returned an HTML login page (sheet is not link-shared). "
                "Autolysis supports link-shared CSV sheets only, not private OAuth."
            )
        raise ValueError(f"Expected CSV response from Google Sheets, got Content-Type '{mime}'.")


def _stream_csv_to_temp_file(resp, tmp_path: str, max_bytes: int) -> int:
    total = 0
    checked_head = False
    with open(tmp_path, "wb") as handle:
        for chunk in resp.iter_content(chunk_size=65_536):
            if not chunk:
                continue
            if not checked_head:
                head = chunk.lstrip()[:64].lower()
                if head.startswith((b"<!doctype html", b"<html")):
                    raise ValueError(
                        "Google Sheet returned HTML instead of CSV (verify link-sharing is enabled)."
                    )
                checked_head = True
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    f"Google Sheets export exceeds {max(1, max_bytes // (1024 * 1024))} MB safety limit."
                )
            handle.write(chunk)
    if total == 0:
        raise ValueError("Google Sheet export returned an empty file.")
    return total


def build_sheets_csv_url(sheet_id: str, gid: str = "0") -> str:
    clean_id = (sheet_id or "").strip()
    if not _SHEET_ID_RE.match(clean_id):
        raise ValueError("Invalid Google Sheet ID format.")
    clean_gid = (str(gid or "0")).strip()
    if not clean_gid.isdigit():
        raise ValueError("Google Sheet gid must be numeric.")
    return f"https://docs.google.com/spreadsheets/d/{clean_id}/export?format=csv&gid={clean_gid}"


def download_google_sheet_csv_to_file(
    sheet_id: str,
    dest_path: str,
    gid: str = "0",
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    max_bytes: int | None = None,
    resolve_dns: bool = True,
) -> int:
    """Stream a link-shared Google Sheet CSV directly to `dest_path` (low RAM)."""
    require_connectors_enabled()
    url, host, ips = validate_https_url_with_ips(
        build_sheets_csv_url(sheet_id, gid),
        allowed_hosts=_ALLOWED_SHEETS_HOSTS,
        resolve_dns=resolve_dns,
    )
    byte_cap = min(int(max_bytes), get_max_connector_bytes()) if max_bytes is not None else get_max_connector_bytes()
    timeout = min(int(timeout_seconds), 15)

    try:
        for _ in range(_MAX_REDIRECTS + 1):
            session = make_pinned_https_session(host, ips)
            try:
                with session.get(url, timeout=timeout, allow_redirects=False, stream=True) as resp:
                    if resp.status_code in {301, 302, 303, 307, 308}:
                        loc = resp.headers.get("Location", "")
                        if not loc:
                            raise ValueError("Blocked empty redirect from Google Sheets export.")
                        next_url = urljoin(url, loc)
                        host, ips = _validate_sheets_redirect_with_ips(next_url, resolve_dns=resolve_dns)
                        url = next_url
                        continue
                    resp.raise_for_status()
                    _check_csv_content_type(resp.headers.get("Content-Type", ""))
                    return _stream_csv_to_temp_file(resp, dest_path, byte_cap)
            finally:
                session.close()
    except Exception:
        try:
            if os.path.exists(dest_path):
                os.remove(dest_path)
        except OSError:
            pass
        raise
    raise ValueError("Too many redirects while fetching Google Sheet.")


def test_google_sheet_csv(
    sheet_id: str,
    gid: str = "0",
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    resolve_dns: bool = True,
) -> dict:
    """Lightweight probe checking link-sharing CSV headers and first chunk only."""
    require_connectors_enabled()
    url, host, ips = validate_https_url_with_ips(
        build_sheets_csv_url(sheet_id, gid),
        allowed_hosts=_ALLOWED_SHEETS_HOSTS,
        resolve_dns=resolve_dns,
    )
    timeout = min(int(timeout_seconds), 10)
    for _ in range(_MAX_REDIRECTS + 1):
        session = make_pinned_https_session(host, ips)
        try:
            with session.get(url, timeout=timeout, allow_redirects=False, stream=True) as resp:
                if resp.status_code in {301, 302, 303, 307, 308}:
                    loc = resp.headers.get("Location", "")
                    if not loc:
                        raise ValueError("Blocked empty redirect from Google Sheets export.")
                    next_url = urljoin(url, loc)
                    host, ips = _validate_sheets_redirect_with_ips(next_url, resolve_dns=resolve_dns)
                    url = next_url
                    continue
                resp.raise_for_status()
                _check_csv_content_type(resp.headers.get("Content-Type", ""))
                first = next(resp.iter_content(chunk_size=1024), b"")
                head = first.lstrip()[:64].lower()
                if head.startswith((b"<!doctype html", b"<html")):
                    raise ValueError("Google Sheet returned HTML instead of CSV (verify link-sharing is enabled).")
                if not first:
                    raise ValueError("Google Sheet export returned an empty file.")
                return {
                    "ok": True,
                    "warnings": ["Link-shared CSV only (not private OAuth)."],
                    "message": "Link-shared CSV reachable.",
                }
        finally:
            session.close()
    raise ValueError("Too many redirects while testing Google Sheet.")


def fetch_google_sheet_csv(
    sheet_id: str,
    gid: str = "0",
    timeout_seconds: int = CONNECTOR_TIMEOUT_SECONDS,
    max_rows: int | None = None,
    resolve_dns: bool = True,
) -> pl.DataFrame:
    """Stream a link-shared Google Sheet CSV to a temp file and load capped rows into Polars."""
    row_cap = min(int(max_rows), get_max_connector_rows()) if max_rows is not None else get_max_connector_rows()
    fd, tmp_path = tempfile.mkstemp(prefix="autolysis_sheet_", suffix=".csv")
    os.close(fd)
    try:
        download_google_sheet_csv_to_file(
            sheet_id=sheet_id,
            dest_path=tmp_path,
            gid=gid,
            timeout_seconds=timeout_seconds,
            resolve_dns=resolve_dns,
        )
        return pl.read_csv(tmp_path, n_rows=row_cap, ignore_errors=True)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
