"""Phase 5 tests for read-only connectors, SSRF denylist, and feature-flag gating."""

import pytest

from app import app
from services.connectors.base import (
    is_blocked_ip,
    validate_https_url,
    validate_safe_host,
)
from services.connectors.google_sheets import build_sheets_csv_url
from services.connectors.postgres_ro import fetch_readonly_postgres
from services.connectors.stripe_ro import fetch_stripe_resource


@pytest.mark.parametrize("ip", [
    "127.0.0.1",
    "10.0.0.5",
    "172.16.0.10",
    "192.168.1.1",
    "169.254.169.254",
    "0.0.0.0",
    "::1",
])
def test_ssrf_blocks_private_loopback_and_metadata_ips(ip):
    assert is_blocked_ip(ip) is True
    with pytest.raises(ValueError):
        validate_safe_host(ip, resolve_dns=False)


def test_ssrf_blocks_localhost_http_and_embedded_creds():
    with pytest.raises(ValueError):
        validate_safe_host("localhost", resolve_dns=False)
    with pytest.raises(ValueError):
        validate_https_url("http://docs.google.com/spreadsheets/d/1234567890", resolve_dns=False)
    with pytest.raises(ValueError):
        validate_https_url("https://user:pass@api.stripe.com/v1/charges", resolve_dns=False)
    with pytest.raises(ValueError):
        validate_https_url("https://evil.example/data", allowed_hosts={"api.stripe.com"}, resolve_dns=False)


def test_connectors_disabled_by_default_and_api_returns_503(monkeypatch):
    monkeypatch.setenv("ENABLE_CONNECTORS", "false")
    monkeypatch.setenv("REQUIRE_AUTH", "false")

    res = app.test_client().get("/api/v1/connectors")
    assert res.status_code == 503
    assert res.get_json()["enabled"] is False

    with pytest.raises(PermissionError):
        fetch_readonly_postgres("postgresql://8.8.8.8/db", "SELECT 1", resolve_dns=False)
    with pytest.raises(PermissionError):
        fetch_stripe_resource("rk_test_123", "charges", resolve_dns=False)


def test_postgres_connector_rejects_write_sql(monkeypatch):
    monkeypatch.setenv("ENABLE_CONNECTORS", "true")
    with pytest.raises(ValueError):
        fetch_readonly_postgres("postgresql://93.184.216.34/db", "DROP TABLE users", resolve_dns=False)


def test_google_sheets_url_and_stripe_resource_validation(monkeypatch):
    monkeypatch.setenv("ENABLE_CONNECTORS", "true")
    url = build_sheets_csv_url("1AbCdEfGhIjKlMnOpQrStUv", "0")
    assert url.startswith("https://docs.google.com/spreadsheets/d/")
    with pytest.raises(ValueError):
        build_sheets_csv_url("bad/id", "0")
    with pytest.raises(ValueError):
        fetch_stripe_resource("rk_test_123", "secrets", resolve_dns=False)
