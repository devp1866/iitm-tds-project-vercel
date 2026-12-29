"""Regression tests for QA/security audit fixes across Phases 1–5."""

import hashlib
import hmac
import json
import time
from unittest.mock import patch

import pytest

from app import app
from models.db import cancel_job, create_job, get_job, update_job_status
from models.repositories import (
    reset_memory_repositories,
    workspaces_repo,
)
from services.analysis import read_dataset
from services.api_v1 import reset_schedule_idempotency
from services.badge import build_receipt_data
from services.connectors.base import is_blocked_ip, validate_safe_host
from services.connectors.postgres_ro import fetch_readonly_postgres
from services.connectors.stripe_ro import fetch_stripe_resource
from services.llm import _fallback_story
from services.numeric_verifier import verify_story_claims
from services.sql_validator import validate_readonly_sql
from services.storage import StorageRepository


def test_crit01_read_dataset_rejects_corrupt_xlsx(tmp_path):
    bad = tmp_path / "fake.xlsx"
    bad.write_bytes(b"not a zip archive")
    with pytest.raises(ValueError, match="not a valid XLSX archive"):
        read_dataset(str(bad), "xlsx")


def test_crit02_ssrf_blocks_cgnat_ipv4_mapped_and_non_canonical():
    assert is_blocked_ip("100.64.0.1") is True
    assert is_blocked_ip("100.100.100.200") is True
    assert is_blocked_ip("::ffff:127.0.0.1") is True
    for bad_host in ("2130706433", "0x7f000001", "127.1"):
        with pytest.raises(ValueError):
            validate_safe_host(bad_host, resolve_dns=False)


def test_crit02_postgres_rejects_multihost_and_extra_params(monkeypatch):
    monkeypatch.setenv("ENABLE_CONNECTORS", "true")
    with pytest.raises(ValueError):
        fetch_readonly_postgres("postgresql://u:p@example.com,127.0.0.1/db", "SELECT 1", resolve_dns=False)
    with pytest.raises(ValueError, match="query parameter"):
        fetch_readonly_postgres("postgresql://u:p@8.8.8.8/db?hostaddr=127.0.0.1", "SELECT 1", resolve_dns=False)


def test_high01_no_self_upgrade_and_owner_cannot_be_demoted(monkeypatch):
    reset_memory_repositories()
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    client = app.test_client()

    ws_res = client.post("/api/v1/workspaces", json={"name": "Team A", "plan_tier": "enterprise", "region": "ap-southeast-1"})
    assert ws_res.status_code == 201
    ws = ws_res.get_json()["workspace"]
    assert ws["plan_tier"] == "free"

    usage_res = client.get("/api/v1/usage?tier=enterprise")
    assert usage_res.status_code == 200
    assert usage_res.get_json()["plan_tier"] == "free"

    ws_id = ws["id"]
    workspaces_repo.add_or_update_member(ws_id, "local-dev", "admin-user", "admin")
    with pytest.raises(PermissionError):
        workspaces_repo.add_or_update_member(ws_id, "admin-user", "local-dev", "viewer")


def test_high02_failed_digest_does_not_poison_idempotency(monkeypatch):
    reset_schedule_idempotency()
    secret = "test_secret_webhook_regression_12345"
    monkeypatch.setenv("SCHEDULE_WEBHOOK_SECRET", secret)
    raw = json.dumps({"recipient_email": "ops@example.com", "report_title": "Test"}).encode("utf-8")
    now = int(time.time())
    sig = "sha256=" + hmac.new(secret.encode(), f"{now}.".encode() + raw, hashlib.sha256).hexdigest()
    headers = {
        "X-Autolysis-Timestamp": str(now),
        "X-Autolysis-Signature": sig,
        "X-Autolysis-Idempotency-Key": "retry-key-1",
    }
    client = app.test_client()
    with patch("services.api_v1.send_transactional_email", side_effect=[(False, "down"), (True, "sent")]):
        r1 = client.post("/api/v1/schedules/s1/trigger", data=raw, content_type="application/json", headers=headers)
        r2 = client.post("/api/v1/schedules/s1/trigger", data=raw, content_type="application/json", headers=headers)
    assert r1.get_json()["delivered"] is False
    assert r2.get_json()["status"] == "triggered"
    assert r2.get_json()["delivered"] is True


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM dataset, 'https://evil.example/data.csv'",
        "SELECT * FROM E'https://evil.example/data.csv'",
        "SELECT $$hello$$ FROM dataset",
        "SELECT * FROM pragma_database_list()",
        "SELECT * FROM duckdb_secrets()",
        "SELECT pg_read_file('/etc/passwd')",
    ],
)
def test_high03_sql_validator_blocks_bypasses(sql):
    with pytest.raises(ValueError):
        validate_readonly_sql(sql)


def test_high04_med08_cancel_job_tri_state_and_no_overwrite():
    job_id = "job-cancel-reg-1"
    create_job(job_id, "sample.csv", "csv", owner_id="owner-1")
    assert cancel_job(job_id, "other-user") is None
    assert cancel_job(job_id, "owner-1") is True
    assert cancel_job(job_id, "owner-1") is False
    # Background thread finishing late must NOT overwrite cancelled status
    update_job_status(job_id, "done", progress=100, progress_label="Done")
    assert get_job(job_id, "owner-1")["status"] == "cancelled"


def test_high09_stripe_requires_restricted_rk_key(monkeypatch):
    monkeypatch.setenv("ENABLE_CONNECTORS", "true")
    with pytest.raises(ValueError, match="rk_"):
        fetch_stripe_resource("sk_test_12345", "invoices", resolve_dns=False)


def test_high08_metrics_constant_time_and_fail_closed(monkeypatch):
    client = app.test_client()
    monkeypatch.setenv("METRICS_TOKEN", "strong_metrics_token_123456")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer strong_metrics_token_123456"}).status_code == 200
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    assert client.get("/metrics").status_code == 503


def test_med04_med06_med07_med11_regressions(monkeypatch):
    # MED-04: embed_html escapes quotes/HTML in site_url
    receipt = build_receipt_data({"filename": "a.csv", "summary_context": "{}"}, "tok_1", 'https://x.test/" onclick="alert(1)')
    assert 'onclick="' not in receipt["embed_html"] or "&quot;" in receipt["embed_html"]

    # MED-06: zero numeric claims flagged as no_claims
    v = verify_story_claims("No numbers here at all.", {"shape": {"rows": 10}, "numeric_aggregates": {}})
    assert v["status"] == "no_claims"
    assert v["checked_count"] == 0

    # MED-07: missing shape.rows does not crash _fallback_story
    md = _fallback_story({"filename": "empty.csv", "shape": {}})
    assert "Executive Summary" in md

    # MED-11: S3 backend stays local-disk when flag is false, and fails closed without keys when true
    monkeypatch.setenv("ENABLE_PERSISTENT_STORAGE", "false")
    monkeypatch.setenv("STORAGE_BUCKET", "my-bucket")
    monkeypatch.setenv("STORAGE_ENDPOINT_URL", "https://s3.example.com")
    assert StorageRepository().backend_name == "local-disk"
    monkeypatch.setenv("ENABLE_PERSISTENT_STORAGE", "true")
    monkeypatch.delenv("STORAGE_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("STORAGE_SECRET_ACCESS_KEY", raising=False)
    repo = StorageRepository()
    with pytest.raises(RuntimeError, match="STORAGE_ACCESS_KEY_ID"):
        repo.put_object("reports/x.parquet", b"abc")
