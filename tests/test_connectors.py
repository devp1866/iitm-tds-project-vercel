"""Phase 4 tests for hardened read-only connectors, MultiFernet + OCI KMS seam, and API routes."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import polars as pl
import pytest
from cryptography.exceptions import InvalidTag
from cryptography.fernet import Fernet

from app import app
from jobs import job_queue
from models import db
from models.repositories import (
    connectors_repo,
    reset_memory_repositories,
    workspaces_repo,
)
from services.connectors import base as conn_base
from services.connectors import google_sheets, postgres_ro, stripe_ro


def _setup(monkeypatch):
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    db._mock_store.clear()
    reset_memory_repositories()


def _as_user(monkeypatch, uid: str, email: str = "u@example.com"):
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    monkeypatch.setattr(
        "services.auth._verify_token",
        lambda token: {"uid": uid, "email": email, "email_verified": True} if token == f"tok-{uid}" else None,
    )
    return {"Authorization": f"Bearer tok-{uid}"}


class _FakeOciKmsClient:
    """In-memory mock of oci.key_management.KmsCryptoClient for envelope round-trip tests."""

    def __init__(self):
        self._deks: dict[str, tuple[bytes, dict | None]] = {}

    def generate_data_encryption_key(self, details):
        dek = os.urandom(32)
        aad = details["associated_data"] if isinstance(details, dict) else details.associated_data
        edek = base64.b64encode(f"wrapped-{len(self._deks)}".encode("utf-8")).decode("ascii")
        self._deks[edek] = (dek, aad)
        return SimpleNamespace(
            data=SimpleNamespace(
                plaintext=base64.b64encode(dek).decode("ascii"),
                ciphertext=edek,
            )
        )

    def decrypt(self, details):
        edek = details["ciphertext"] if isinstance(details, dict) else details.ciphertext
        aad = details["associated_data"] if isinstance(details, dict) else details.associated_data
        dek, orig_aad = self._deks[edek]
        if aad != orig_aad:
            raise ValueError("KMS AAD mismatch")
        return SimpleNamespace(data=SimpleNamespace(plaintext=base64.b64encode(dek).decode("ascii")))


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
    assert conn_base.is_blocked_ip(ip) is True
    with pytest.raises(ValueError):
        conn_base.validate_safe_host(ip, resolve_dns=False)


def test_ssrf_blocks_localhost_http_and_embedded_creds():
    with pytest.raises(ValueError):
        conn_base.validate_safe_host("localhost", resolve_dns=False)
    with pytest.raises(ValueError):
        conn_base.validate_https_url("http://docs.google.com/spreadsheets/d/1234567890", resolve_dns=False)
    with pytest.raises(ValueError):
        conn_base.validate_https_url("https://user:pass@api.stripe.com/v1/charges", resolve_dns=False)
    with pytest.raises(ValueError):
        conn_base.validate_https_url("https://evil.example/data", allowed_hosts={"api.stripe.com"}, resolve_dns=False)


def test_pinned_https_session_disables_env_proxy_and_pins_host():
    session = conn_base.make_pinned_https_session("docs.google.com", ["142.250.1.10"])
    try:
        assert session.trust_env is False
        adapter = session.adapters["https://"]
        assert isinstance(adapter, conn_base.PinnedHTTPSAdapter)
        pool = adapter.poolmanager.pool_classes_by_scheme["https"]("docs.google.com", 443)
        assert pool._pinned_ip == "142.250.1.10"
        conn = pool._new_conn()
        assert conn.pinned_ip == "142.250.1.10"
        assert conn.assert_hostname == "docs.google.com"
        other = adapter.poolmanager.pool_classes_by_scheme["https"]("evil.example", 443)
        assert other._pinned_ip is None
    finally:
        session.close()


def test_multifernet_rotation_legacy_compat_and_fail_closed(monkeypatch):
    monkeypatch.setenv("CONNECTOR_KMS_PROVIDER", "fernet")
    monkeypatch.delenv("CONNECTOR_ENCRYPTION_KEYS", raising=False)
    monkeypatch.delenv("CONNECTOR_ENCRYPTION_KEY", raising=False)
    with pytest.raises(RuntimeError):
        conn_base.encrypt_credential("rk_test_abc123456789")

    old_key = Fernet.generate_key().decode("utf-8")
    new_key = Fernet.generate_key().decode("utf-8")

    # Legacy unprefixed token encrypted with old key
    legacy_tok = Fernet(old_key.encode("utf-8")).encrypt(b"rk_test_legacysecret").decode("utf-8")
    monkeypatch.setenv("CONNECTOR_ENCRYPTION_KEYS", f"{new_key},{old_key}")
    assert conn_base.decrypt_credential(legacy_tok) == "rk_test_legacysecret"
    assert conn_base.needs_credential_reencrypt(legacy_tok) is True

    # Prefixed old-key token triggers lazy re-encryption to new primary key
    old_prefixed = "fernet:v1:" + Fernet(old_key.encode("utf-8")).encrypt(b"rk_test_oldprefixed").decode("utf-8")
    assert conn_base.decrypt_credential(old_prefixed) == "rk_test_oldprefixed"
    assert conn_base.needs_credential_reencrypt(old_prefixed) is True

    new_prefixed = conn_base.encrypt_credential("rk_test_fresh12345")
    assert new_prefixed.startswith("fernet:v1:")
    assert conn_base.decrypt_credential(new_prefixed) == "rk_test_fresh12345"
    assert conn_base.needs_credential_reencrypt(new_prefixed) is False


def test_oci_vault_envelope_roundtrip_aad_binding_and_fernet_migration(monkeypatch):
    fake_client = _FakeOciKmsClient()
    fernet_key = Fernet.generate_key().decode("utf-8")
    monkeypatch.setenv("CONNECTOR_ENCRYPTION_KEYS", fernet_key)
    monkeypatch.setenv("CONNECTOR_KMS_PROVIDER", "fernet")
    legacy_fernet_ct = conn_base.encrypt_credential("rk_test_migrates_cleanly")

    monkeypatch.setenv("CONNECTOR_KMS_PROVIDER", "oci_vault")
    monkeypatch.setenv("OCI_KMS_CRYPTO_ENDPOINT", "https://fake-crypto.kms.ap-hyderabad-1.oraclecloud.com")
    monkeypatch.setenv("OCI_KMS_KEY_ID", "ocid1.key.oc1.hyd.testkey")
    monkeypatch.setattr(conn_base, "_get_oci_crypto_client", lambda endpoint: fake_client)

    # Render -> OCI zero-downtime migration: still decrypts fernet:v1: and flags re-encrypt
    assert conn_base.decrypt_credential(legacy_fernet_ct) == "rk_test_migrates_cleanly"
    assert conn_base.needs_credential_reencrypt(legacy_fernet_ct) is True

    # Native OCI envelope round-trip with workspace/kind AAD binding
    aad = {"workspace_id": "ws_123", "kind": "stripe_ro"}
    oci_ct = conn_base.encrypt_credential("rk_test_oci_envelope", aad=aad)
    assert oci_ct.startswith("oci:v1:")
    assert conn_base.decrypt_credential(oci_ct, aad=aad) == "rk_test_oci_envelope"
    assert conn_base.needs_credential_reencrypt(oci_ct) is False

    # Tampered workspace AAD must fail decryption
    with pytest.raises((ValueError, InvalidTag)):
        conn_base.decrypt_credential(oci_ct, aad={"workspace_id": "ws_other", "kind": "stripe_ro"})


def test_sanitize_connector_error_redacts_secrets_dsns_and_truncates():
    raw = (
        "psycopg failed for postgresql://ro:superpass@db.example.com/app?sslmode=require\n"
        "Bearer abc.def.ghi rk_live_1234567890abcdef sk_live_secret "
        "https://docs.google.com/spreadsheets/d/abc?token=secret123 " + ("x" * 300)
    )
    clean = conn_base.sanitize_connector_error(raw, secrets=["superpass"])
    assert "superpass" not in clean
    assert "abc.def.ghi" not in clean
    assert "rk_live_1234567890abcdef" not in clean
    assert "sk_live_secret" not in clean
    assert "secret123" not in clean
    assert "\n" not in clean
    assert len(clean) <= 240


def test_connectors_disabled_by_default_and_api_returns_503(monkeypatch):
    monkeypatch.setenv("ENABLE_CONNECTORS", "false")
    monkeypatch.setenv("REQUIRE_AUTH", "false")

    client = app.test_client()
    res = client.get("/api/v1/connectors")
    assert res.status_code == 503
    assert res.get_json()["enabled"] is False
    assert client.post("/api/v1/connectors/con_1/test", json={"workspace_id": "ws_1"}).status_code == 503
    assert client.post("/api/v1/connectors/con_1/preview", json={"workspace_id": "ws_1"}).status_code == 503
    assert client.post("/api/v1/connectors/con_1/analyze", json={"workspace_id": "ws_1"}).status_code == 503

    with pytest.raises(PermissionError):
        postgres_ro.fetch_readonly_postgres("postgresql://8.8.8.8/db", "SELECT 1", resolve_dns=False)
    with pytest.raises(PermissionError):
        stripe_ro.fetch_stripe_resource("rk_test_123", "charges", resolve_dns=False)


def test_google_sheets_rejects_html_and_streams_csv(monkeypatch, tmp_path):
    monkeypatch.setenv("ENABLE_CONNECTORS", "true")
    sid, gid = google_sheets.parse_sheet_id_and_gid(
        "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUv/edit#gid=42"
    )
    assert sid == "1AbCdEfGhIjKlMnOpQrStUv" and gid == "42"

    class _FakeResp:
        def __init__(self, ctype, chunks):
            self.status_code = 200
            self.headers = {"Content-Type": ctype}
            self._chunks = chunks

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=65536):
            for c in self._chunks:
                yield c

    class _FakeSession:
        def __init__(self, resp):
            self._resp = resp

        def get(self, *args, **kwargs):
            return self._resp

        def close(self):
            return None

    # Private sheet returns HTTP 200 text/html -> must reject and remove temp file
    bad_file = tmp_path / "bad.csv"
    monkeypatch.setattr(
        google_sheets,
        "make_pinned_https_session",
        lambda host, ips: _FakeSession(_FakeResp("text/html; charset=utf-8", [b"<!doctype html><html>login</html>"])),
    )
    with pytest.raises(ValueError, match="HTML login page"):
        google_sheets.download_google_sheet_csv_to_file(sid, str(bad_file), resolve_dns=False)
    assert not bad_file.exists()

    # Valid CSV streams cleanly
    good_file = tmp_path / "good.csv"
    monkeypatch.setattr(
        google_sheets,
        "make_pinned_https_session",
        lambda host, ips: _FakeSession(_FakeResp("text/csv", [b"id,mrr\n1,100\n2,200\n"])),
    )
    total = google_sheets.download_google_sheet_csv_to_file(sid, str(good_file), resolve_dns=False)
    assert total > 0 and good_file.exists()
    df = pl.read_csv(good_file)
    assert df.shape == (2, 2)


def test_postgres_columnar_read_and_warnings(monkeypatch):
    monkeypatch.setenv("ENABLE_CONNECTORS", "true")
    with pytest.raises(ValueError):
        postgres_ro.fetch_readonly_postgres("postgresql://93.184.216.34/db", "DROP TABLE users", resolve_dns=False)

    batches = [[(1, "a"), (2, "b")], [(3, "c")], []]

    class _FakeCursor:
        def __init__(self):
            self.description = [SimpleNamespace(name="id"), SimpleNamespace(name="code")]
            self._is_super_query = False
            self._bi = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql):
            self._is_super_query = "is_superuser" in sql
            return self

        def fetchone(self):
            return ("on",) if self._is_super_query else (1,)

        def fetchmany(self, size):
            out = batches[self._bi]
            self._bi += 1
            return out

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return _FakeCursor()

    monkeypatch.setattr(postgres_ro.psycopg, "connect", lambda **kw: _FakeConn())
    df, warns = postgres_ro.fetch_readonly_postgres_with_warnings(
        "postgresql://ro:pw@93.184.216.34/db?sslmode=require",
        "SELECT id, code FROM items",
        resolve_dns=False,
    )
    assert df.shape == (3, 2)
    assert df.columns == ["id", "code"]
    assert any("sslmode=require" in w for w in warns)
    assert any("superuser" in w.lower() for w in warns)


def test_stripe_pagination_and_json_nested_fields(monkeypatch):
    monkeypatch.setenv("ENABLE_CONNECTORS", "true")
    pages = [
        {"data": [{"id": "ch_1", "amount": 500, "metadata": {"plan": "pro"}}], "has_more": True},
        {"data": [{"id": "ch_2", "amount": 900, "metadata": {"plan": "team"}}], "has_more": False},
    ]
    seen_params = []

    class _FakeResp:
        def __init__(self, obj):
            self._raw = json.dumps(obj).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=65536):
            yield self._raw

    class _FakeSession:
        def get(self, url, params=None, **kw):
            seen_params.append(dict(params or {}))
            idx = 0 if "starting_after" not in (params or {}) else 1
            return _FakeResp(pages[idx])

        def close(self):
            return None

    monkeypatch.setattr(stripe_ro, "make_pinned_https_session", lambda h, i: _FakeSession())
    df, warns = stripe_ro.fetch_stripe_resource_with_warnings("rk_test_1234567890", "charges", resolve_dns=False)
    assert df.height == 2
    assert seen_params[1]["starting_after"] == "ch_1"
    assert json.loads(df["metadata"][0]) == {"plan": "pro"}
    assert warns == []

    with pytest.raises(ValueError):
        stripe_ro.fetch_stripe_resource("rk_test_123", "secrets", resolve_dns=False)


def test_connector_endpoints_rbac_no_store_and_capacity_cleanup(monkeypatch, tmp_path):
    _setup(monkeypatch)
    monkeypatch.setenv("ENABLE_CONNECTORS", "true")
    monkeypatch.setenv("CONNECTOR_KMS_PROVIDER", "fernet")
    monkeypatch.setenv("CONNECTOR_ENCRYPTION_KEYS", Fernet.generate_key().decode("utf-8"))
    app.config["UPLOAD_FOLDER"] = str(tmp_path)

    ws = workspaces_repo.create_workspace("owner-1", "Acme Data", retention_days=7)
    ws_id = ws["id"]
    workspaces_repo.add_or_update_member(ws_id, "owner-1", "viewer-1", "viewer")

    client = app.test_client()
    owner_hdr = _as_user(monkeypatch, "owner-1")

    # sk_ keys blocked
    bad = client.post(
        "/api/v1/connectors",
        headers=owner_hdr,
        json={"workspace_id": ws_id, "kind": "stripe_ro", "label": "Bad", "credential": "sk_test_1234567890abcdef"},
    )
    assert bad.status_code == 400
    assert "sk_" in bad.get_json()["error"]

    # Create valid connector
    ok = client.post(
        "/api/v1/connectors",
        headers=owner_hdr,
        json={
            "workspace_id": ws_id,
            "kind": "stripe_ro",
            "label": "Billing RO",
            "credential": "rk_test_1234567890abcdef",
            "config_meta": {"resource": "charges"},
        },
    )
    assert ok.status_code == 201
    conn_id = ok.get_json()["connector"]["id"]
    assert "encrypted_secret" not in ok.get_json()["connector"]

    # Viewer gets 403 on test/preview/analyze
    viewer_hdr = _as_user(monkeypatch, "viewer-1")
    for suffix in ("test", "preview", "analyze"):
        r = client.post(f"/api/v1/connectors/{conn_id}/{suffix}", headers=viewer_hdr, json={"workspace_id": ws_id})
        assert r.status_code == 403

    # Test persists OK status
    owner_hdr = _as_user(monkeypatch, "owner-1")
    monkeypatch.setattr(
        "services.api_v1.run_connector_test",
        lambda conn, sec, timeout_seconds=10: {"ok": True, "status": "ok", "warnings": [], "message": "OK", "latency_ms": 12},
    )
    t_res = client.post(f"/api/v1/connectors/{conn_id}/test", headers=owner_hdr, json={"workspace_id": ws_id})
    assert t_res.status_code == 200
    assert t_res.get_json()["last_test_status"] == "ok"
    listed = connectors_repo.list_connectors(ws_id, "owner-1")
    assert listed[0]["last_test_status"] == "ok" and listed[0]["last_tested_at"]

    # Preview returns schema-only + Cache-Control: no-store
    monkeypatch.setattr(
        "services.api_v1.run_connector_preview",
        lambda conn, sec, max_rows=50, timeout_seconds=10: {
            "kind": "stripe_ro",
            "columns": [{"name": "id", "dtype": "String", "null_count": 0}],
            "row_count_sampled": 5,
            "warnings": [],
            "latency_ms": 9,
            "raw_rows_returned": False,
        },
    )
    p_res = client.post(f"/api/v1/connectors/{conn_id}/preview", headers=owner_hdr, json={"workspace_id": ws_id})
    assert p_res.status_code == 200
    assert p_res.headers.get("Cache-Control") == "no-store"
    assert p_res.get_json()["raw_rows_returned"] is False

    # Analyze cleans up temp snapshot file when JobCapacityError triggers 429
    def _fake_snapshot(conn, sec, folder, jid, timeout_seconds=10):
        fp = os.path.join(folder, f"{jid}.parquet")
        with open(fp, "wb") as f:
            f.write(b"temp")
        return fp, "billing.parquet", "parquet", []

    monkeypatch.setattr("services.api_v1.write_connector_snapshot", _fake_snapshot)

    def _busy(**kw):
        raise job_queue.JobCapacityError("Busy")

    monkeypatch.setattr(job_queue, "submit_job", _busy)
    a_res = client.post(f"/api/v1/connectors/{conn_id}/analyze", headers=owner_hdr, json={"workspace_id": ws_id})
    assert a_res.status_code == 429
    assert a_res.headers.get("Retry-After") == "15"
    assert list(tmp_path.iterdir()) == []


def test_alembic_0008_upgrade_and_downgrade_sql():
    up = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head", "--sql"], capture_output=True, text=True, check=False)
    assert up.returncode == 0, up.stderr
    assert "last_test_status" in up.stdout
    down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0008_connector_test_status:0007_ws_reports", "--sql"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert down.returncode == 0, down.stderr
    assert "DROP COLUMN IF EXISTS last_test_error" in down.stdout
