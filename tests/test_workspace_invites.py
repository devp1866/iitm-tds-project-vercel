"""Phase 2 tests for Workspace Email Invitations, Member Management & Alembic 0006."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import patch

from app import app
from models import db
from models.repositories import (
    _MEM_STATE,
    api_keys_repo,
    invites_repo,
    reset_memory_repositories,
    workspaces_repo,
)
from services.api_v1 import reset_invite_rate_limits


def _setup(monkeypatch):
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    db._mock_store.clear()
    reset_memory_repositories()
    reset_invite_rate_limits()


def _as_user(monkeypatch, uid: str, email: str, verified: bool = True):
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    monkeypatch.setattr(
        "services.auth._verify_token",
        lambda token: {
            "uid": uid,
            "email": email,
            "email_verified": verified,
        } if token == f"tok-{uid}" else None,
    )
    return {"Authorization": f"Bearer tok-{uid}"}


def test_alembic_0006_upgrade_and_downgrade_sql():
    up = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head", "--sql"], capture_output=True, text=True, check=False)
    assert up.returncode == 0, up.stderr
    assert "CREATE TABLE autolysis_workspace_invites" in up.stdout
    assert "uq_ws_invites_pending_email" in up.stdout

    down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0006_ws_invites:0005_v3_phase4_billing", "--sql"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert down.returncode == 0, down.stderr
    assert "DROP TABLE autolysis_workspace_invites" in down.stdout


def test_invite_zero_enumeration_hashed_token_and_manual_link(monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setenv("EMAIL_PROVIDER", "web3forms")
    ws = workspaces_repo.create_workspace("owner-1", "Acme Growth")
    ws_id = ws["id"]
    client = app.test_client()
    owner_hdr = _as_user(monkeypatch, "owner-1", "priya@acme.com", verified=True)

    # Ensure firebase get_user_by_email is never called (prevents email enumeration).
    with patch("firebase_admin.auth.get_user_by_email", side_effect=AssertionError("must not enumerate")):
        r1 = client.post(f"/api/v1/workspaces/{ws_id}/invites", json={"email": "rohan@acme.com", "role": "editor"}, headers=owner_hdr)
        r2 = client.post(f"/api/v1/workspaces/{ws_id}/invites", json={"email": "ghost@unknown.example", "role": "viewer"}, headers=owner_hdr)

    assert r1.status_code == 202
    assert r2.status_code == 202
    assert set(r1.get_json().keys()) == set(r2.get_json().keys())
    assert r1.get_json()["delivery"] == "manual_link"
    share_url = r1.get_json()["share_url"]
    raw_token = share_url.split("invite_token=")[1]

    # Plaintext token must never be stored in repository state.
    for iv in _MEM_STATE["invites"].values():
        assert iv["token_hash"] != raw_token
        assert len(iv["token_hash"]) == 64

    # Listing invites never returns token_hash.
    listed = client.get(f"/api/v1/workspaces/{ws_id}/invites", headers=owner_hdr)
    assert listed.status_code == 200
    for iv in listed.get_json()["invites"]:
        assert "token_hash" not in iv


def test_invite_accept_requires_verified_matching_email_and_explicit_click(monkeypatch):
    _setup(monkeypatch)
    ws = workspaces_repo.create_workspace("owner-1", "Team X")
    ws_id = ws["id"]
    inv, raw_token = invites_repo.create_invite(ws_id, "owner-1", "rohan@acme.com", "editor")
    client = app.test_client()

    # API key cannot accept invites.
    _, raw_key = api_keys_repo.create_key("owner-1", "Bot", scopes=["admin:workspaces"])
    assert client.post("/api/v1/invites/accept", json={"token": raw_token}, headers={"Authorization": f"Bearer {raw_key}"}).status_code == 403

    # Unverified email cannot list or accept.
    unverified_hdr = _as_user(monkeypatch, "rohan-u", "rohan@acme.com", verified=False)
    assert client.get("/api/v1/invites/mine", headers=unverified_hdr).status_code == 403
    assert client.post("/api/v1/invites/accept", json={"token": raw_token}, headers=unverified_hdr).status_code == 403

    # Wrong verified email cannot accept Rohan's invite.
    wrong_hdr = _as_user(monkeypatch, "eve-u", "eve@other.com", verified=True)
    assert client.post("/api/v1/invites/accept", json={"token": raw_token}, headers=wrong_hdr).status_code == 403

    # Verified Rohan sees invite in /invites/mine and accepts explicitly.
    rohan_hdr = _as_user(monkeypatch, "rohan-u", "rohan@acme.com", verified=True)
    mine = client.get("/api/v1/invites/mine", headers=rohan_hdr)
    assert mine.status_code == 200
    assert mine.get_json()["invites"][0]["id"] == inv["id"]

    ok = client.post("/api/v1/invites/accept", json={"invite_id": inv["id"]}, headers=rohan_hdr)
    assert ok.status_code == 200
    assert workspaces_repo.get_member_role(ws_id, "rohan-u") == "editor"

    # Re-using accepted token fails.
    assert client.post("/api/v1/invites/accept", json={"token": raw_token}, headers=rohan_hdr).status_code == 403


def test_invite_rate_limit_and_member_management_guards(monkeypatch):
    _setup(monkeypatch)
    ws = workspaces_repo.create_workspace("owner-1", "Ops")
    ws_id = ws["id"]
    client = app.test_client()
    owner_hdr = _as_user(monkeypatch, "owner-1", "owner@acme.com", verified=True)

    # 10/hour actor limit -> 11th returns 429 with Retry-After.
    for i in range(10):
        r = client.post(f"/api/v1/workspaces/{ws_id}/invites", json={"email": f"u{i}@acme.com", "role": "viewer"}, headers=owner_hdr)
        assert r.status_code == 202
    r11 = client.post(f"/api/v1/workspaces/{ws_id}/invites", json={"email": "u11@acme.com", "role": "viewer"}, headers=owner_hdr)
    assert r11.status_code == 429
    assert int(r11.headers.get("Retry-After", "0")) > 0

    # Add member, list, update role, block sole owner removal (409), allow removing member.
    workspaces_repo.add_or_update_member(ws_id, "owner-1", "bob-u", "viewer")
    members = client.get(f"/api/v1/workspaces/{ws_id}/members", headers=owner_hdr).get_json()["members"]
    assert len(members) == 2

    upd = client.patch(f"/api/v1/workspaces/{ws_id}/members/bob-u", json={"role": "admin"}, headers=owner_hdr)
    assert upd.status_code == 200
    assert upd.get_json()["member"]["role"] == "admin"

    assert client.delete(f"/api/v1/workspaces/{ws_id}/members/owner-1", headers=owner_hdr).status_code == 409
    assert client.delete(f"/api/v1/workspaces/{ws_id}/members/bob-u", headers=owner_hdr).status_code == 200
    assert workspaces_repo.get_member_role(ws_id, "bob-u") is None


def test_account_menu_copy_uid_present_in_html():
    client = app.test_client()
    html = client.get("/").get_data(as_text=True)
    assert 'id="auth-copy-uid-btn"' in html
    assert 'id="auth-menu-uid"' in html
