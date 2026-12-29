"""
tests/test_phase3_saas.py
Phase 3 persistent SaaS tests: Alembic reversible migrations, workspaces RBAC,
retention policies, scoped API keys, usage quotas, storage signing, and GDPR deletion.
"""

import subprocess
import sys

from app import app
from models import db
from models.repositories import reset_memory_repositories
from services.storage import StorageRepository


def _reset_all(monkeypatch):
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    db._mock_store.clear()
    reset_memory_repositories()


def test_alembic_upgrade_and_downgrade_sql(monkeypatch, tmp_path):
    """Alembic migration 0001_phase3_saas generates valid reversible Postgres DDL."""
    res_up = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head", "--sql"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_up.returncode == 0, res_up.stderr
    assert "CREATE TABLE autolysis_workspaces" in res_up.stdout
    assert "CREATE TABLE autolysis_workspace_members" in res_up.stdout
    assert "CREATE TABLE autolysis_api_keys" in res_up.stdout
    assert "CREATE TABLE autolysis_audit_events" in res_up.stdout
    assert "CREATE TABLE autolysis_usage_records" in res_up.stdout

    res_down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0001_phase3_saas:base", "--sql"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_down.returncode == 0, res_down.stderr
    assert "DROP TABLE autolysis_workspaces" in res_down.stdout


def test_storage_repository_and_signed_tokens(tmp_path, monkeypatch):
    """StorageRepository puts/gets/deletes objects and validates expiring signed tokens."""
    monkeypatch.setenv("STORAGE_LOCAL_DIR", str(tmp_path))
    monkeypatch.delenv("STORAGE_BUCKET", raising=False)
    monkeypatch.delenv("STORAGE_ENDPOINT_URL", raising=False)
    monkeypatch.setenv("SECRET_KEY", "test-phase3-secret")
    repo = StorageRepository()

    meta = repo.put_object("reports/job-xyz.parquet", b"parquet-payload")
    assert meta["bytes"] == len(b"parquet-payload")
    assert repo.get_object("reports/job-xyz.parquet") == b"parquet-payload"

    tok = repo.create_signed_token("reports/job-xyz.parquet", ttl_seconds=120)
    assert repo.verify_signed_token("reports/job-xyz.parquet", tok) is True
    assert repo.verify_signed_token("reports/other.parquet", tok) is False

    assert repo.delete_object("reports/job-xyz.parquet") is True
    assert repo.get_object("reports/job-xyz.parquet") is None


def test_phase3_workspaces_rbac_retention_and_openapi(monkeypatch):
    """v1 workspaces enforce RBAC, retention policies, ownership transfer, and OpenAPI docs."""
    _reset_all(monkeypatch)
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    client = app.test_client()

    spec = client.get("/api/v1/openapi.json")
    assert spec.status_code == 200
    assert spec.get_json()["openapi"] == "3.1.0"

    created = client.post(
        "/api/v1/workspaces",
        json={"name": "Analytics Team", "region": "eu-central-1", "retention_days": 90, "plan_tier": "pro"},
    )
    assert created.status_code == 201
    ws_id = created.get_json()["workspace"]["id"]

    # Member invite & retention update
    inv = client.post(f"/api/v1/workspaces/{ws_id}/members", json={"user_id": "user-bob", "role": "editor"})
    assert inv.status_code == 200
    assert inv.get_json()["member"]["role"] == "editor"

    ret = client.patch(f"/api/v1/workspaces/{ws_id}/retention", json={"retention_days": 180})
    assert ret.status_code == 200
    assert ret.get_json()["retention_days"] == 180

    # Transfer ownership
    xfer = client.post(f"/api/v1/workspaces/{ws_id}/transfer", json={"new_owner_id": "user-bob"})
    assert xfer.status_code == 200

    # Former owner is now 'admin', cannot transfer again
    xfer_again = client.post(f"/api/v1/workspaces/{ws_id}/transfer", json={"new_owner_id": "user-charlie"})
    assert xfer_again.status_code == 403


def test_phase3_api_keys_scopes_revocation_usage_and_deletion(monkeypatch):
    """Scoped API keys authenticate protected routes, respect revocation, and delete account cleans state."""
    _reset_all(monkeypatch)
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    client = app.test_client()

    # Issue a read-only API key while REQUIRE_AUTH=false (local-dev)
    res_key = client.post("/api/v1/api-keys", json={"name": "BI Sync", "scopes": ["read:reports"]})
    assert res_key.status_code == 201
    key_id = res_key.get_json()["api_key"]["id"]
    raw_secret = res_key.get_json()["secret"]
    assert raw_secret.startswith("auto_")

    # Enable strict auth — API key should authenticate /api/v1/usage & /api/v1/workspaces (read)
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    assert client.get("/api/v1/usage").status_code == 401

    usage_res = client.get("/api/v1/usage?tier=pro", headers={"Authorization": f"Bearer {raw_secret}"})
    assert usage_res.status_code == 200
    assert usage_res.get_json()["plan_tier"] == "free"
    assert usage_res.get_json()["limits"]["monthly_jobs"] == 25
    assert usage_res.get_json()["available_tiers"]["pro"]["monthly_jobs"] == 250

    # Read-only key cannot create workspace (missing admin:workspaces scope)
    deny = client.post(
        "/api/v1/workspaces",
        json={"name": "Blocked"},
        headers={"Authorization": f"Bearer {raw_secret}"},
    )
    assert deny.status_code == 403

    # Switch back to local-dev session to revoke key, create report & test deletion cascade
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    db.create_job("j-del", "secret.csv", "csv", owner_id="local-dev")
    db.save_report("j-del", {"filename": "secret.csv", "readme": "# Secret"}, owner_id="local-dev")

    assert client.post("/api/v1/reports/j-del/revoke").status_code == 200
    assert db.get_report_by_job("j-del", "local-dev") is None

    assert client.delete(f"/api/v1/api-keys/{key_id}").status_code == 200
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    assert client.get("/api/v1/usage", headers={"Authorization": f"Bearer {raw_secret}"}).status_code == 401

    monkeypatch.setenv("REQUIRE_AUTH", "false")
    audit = client.get("/api/v1/audit-logs")
    assert audit.status_code == 200
    actions = [e["action"] for e in audit.get_json()["events"]]
    assert "api_key.revoked" in actions
    assert "report.revoked" in actions

    del_res = client.delete("/api/v1/account/data")
    assert del_res.status_code == 200
    assert del_res.get_json()["summary"]["api_keys"] >= 1
    # Verify workspace console UI has no deceptive tier dropdown and includes 6-tab IA
    ws_page = client.get("/workspace").get_data(as_text=True)
    assert 'id="ws-usage-tier-select"' not in ws_page
    assert 'id="ws-active-ws-select"' in ws_page
    assert 'data-ws-tab="developers"' in ws_page
    assert 'id="ws-audit-view-workspace"' in ws_page
