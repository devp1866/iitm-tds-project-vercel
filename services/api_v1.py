"""
services/api_v1.py — Phase 3 Versioned REST API (`/api/v1`)

Exposes team workspaces & RBAC, data retention policies, scoped API keys,
report revocation, account deletion, monthly usage/tier quotas, audit logs,
and an OpenAPI 3.1 specification.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import tempfile
import threading
import time
import uuid

from flask import Blueprint, current_app, g, jsonify, make_response, request
import structlog

from models import db
from models.repositories import (
    RetentionConfirmRequired,
    workspaces_repo,
    invites_repo,
    api_keys_repo,
    audit_repo,
    usage_repo,
    metrics_repo,
    connectors_repo,
    billing_repo,
    authorize_report_access,
    revoke_report,
    delete_user_data,
)
from services.sql_validator import validate_metric_expression
from services.auth import require_auth
from services.billing.base import (
    BILLING_SKUS,
    billing_enabled,
    billing_public_catalog,
    get_razorpay_plan_id,
)
from services.billing.razorpay_provider import RazorpayProvider, verify_razorpay_webhook
from services.connectors import connectors_enabled, sanitize_connector_error
from services.connectors.runner import (
    run_connector_preview,
    run_connector_test,
    write_connector_snapshot,
)
from services.email_service import (
    send_transactional_email,
    render_digest_email_html,
    render_invite_email_html,
)

logger = structlog.get_logger()

api_v1_bp = Blueprint("api_v1", __name__, url_prefix="/api/v1")

_WEBHOOK_REPLAY_WINDOW_S = 300
_IDEMPOTENCY_LOCK = threading.Lock()
_SEEN_IDEMPOTENCY_KEYS: dict[str, float] = {}
_INVITE_RL_LOCK = threading.Lock()
_INVITE_RL_ACTOR: dict[str, list[float]] = {}
_INVITE_RL_WS: dict[str, list[float]] = {}


def reset_schedule_idempotency() -> None:
    """Clear in-memory schedule webhook idempotency cache (used by tests)."""
    with _IDEMPOTENCY_LOCK:
        _SEEN_IDEMPOTENCY_KEYS.clear()


def reset_invite_rate_limits() -> None:
    """Clear in-memory invite rate limit buckets (used by tests)."""
    with _INVITE_RL_LOCK:
        _INVITE_RL_ACTOR.clear()
        _INVITE_RL_WS.clear()


def _check_invite_rate_limit(actor_id: str, workspace_id: str) -> tuple[bool, int]:
    """Enforce 10 invites/hour per actor and 30 invites/day per workspace."""
    now_ts = time.time()
    redis_client = db._get_transient_redis()
    if redis_client:
        try:
            a_key = f"autolysis:rl:invite:actor:{actor_id}:{int(now_ts // 3600)}"
            w_key = f"autolysis:rl:invite:ws:{workspace_id}:{int(now_ts // 86400)}"
            a_cnt = int(redis_client.incr(a_key))
            if a_cnt == 1:
                redis_client.expire(a_key, 3600)
            w_cnt = int(redis_client.incr(w_key))
            if w_cnt == 1:
                redis_client.expire(w_key, 86400)
            if a_cnt > 10:
                return False, 3600 - int(now_ts % 3600)
            if w_cnt > 30:
                return False, 86400 - int(now_ts % 86400)
            return True, 0
        except Exception:
            pass

    with _INVITE_RL_LOCK:
        a_hist = [ts for ts in _INVITE_RL_ACTOR.get(actor_id, []) if now_ts - ts < 3600]
        w_hist = [ts for ts in _INVITE_RL_WS.get(workspace_id, []) if now_ts - ts < 86400]
        if len(a_hist) >= 10:
            retry = max(1, int(3600 - (now_ts - a_hist[0])))
            return False, retry
        if len(w_hist) >= 30:
            retry = max(1, int(86400 - (now_ts - w_hist[0])))
            return False, retry
        a_hist.append(now_ts)
        w_hist.append(now_ts)
        _INVITE_RL_ACTOR[actor_id] = a_hist
        _INVITE_RL_WS[workspace_id] = w_hist
    return True, 0


def _require_verified_user_session() -> tuple[dict | None, tuple | None]:
    user = getattr(g, "current_user", {}) or {}
    if user.get("auth_type") in {"api_key", "guest_demo"}:
        return None, (jsonify({"error": "Team invitations require an authenticated user session."}), 403)
    email = str(user.get("email") or "").strip().lower()
    if not email or user.get("email_verified") is not True:
        return None, (jsonify({"error": "A verified email address is required for workspace invitations."}), 403)
    return {"uid": user["uid"], "email": email}, None


def _verify_schedule_hmac(raw_body: bytes, timestamp_str: str, signature_header: str) -> tuple[bool, str]:
    secret = os.getenv("SCHEDULE_WEBHOOK_SECRET", "").strip()
    if not secret:
        return False, "Scheduled digest webhook is not configured."
    try:
        ts = int((timestamp_str or "").strip())
    except ValueError:
        return False, "Invalid X-Autolysis-Timestamp header."
    if abs(int(time.time()) - ts) > _WEBHOOK_REPLAY_WINDOW_S:
        return False, "Webhook timestamp outside allowed 5-minute replay window."
    expected_hex = hmac.new(
        secret.encode("utf-8"),
        f"{ts}.".encode("utf-8") + raw_body,
        hashlib.sha256,
    ).hexdigest()
    provided = (signature_header or "").strip()
    if not provided.startswith("sha256="):
        return False, "Invalid X-Autolysis-Signature format."
    if not hmac.compare_digest(f"sha256={expected_hex}", provided):
        return False, "Webhook signature verification failed."
    return True, ""


def _enforce_key_workspace(ws_id: str) -> bool:
    """If the authenticated API key is bound to one workspace, deny access to others."""
    user = getattr(g, "current_user", {}) or {}
    if user.get("auth_type") != "api_key":
        return True
    bound = user.get("workspace_id")
    return not bound or bound == ws_id


_MAX_IDEMPOTENCY_KEYS = 10_000


def _json_dict() -> dict:
    """Return parsed JSON object only when it is a dict (prevents 500s on JSON arrays/scalars)."""
    raw = request.get_json(silent=True)
    return raw if isinstance(raw, dict) else {}


def _has_scope(required_scope: str) -> bool:
    """Firebase web users have full user access; API keys must hold the required scope."""
    user = getattr(g, "current_user", {}) or {}
    if user.get("auth_type") != "api_key":
        return True
    scopes = user.get("scopes") or []
    return required_scope in scopes or "admin:workspaces" in scopes


# ─────────────────────────────────────────────────────────────────────────────
# OPENAPI SPECIFICATION
# ─────────────────────────────────────────────────────────────────────────────

@api_v1_bp.route("/openapi.json", methods=["GET"])
def openapi_spec():
    """Return OpenAPI 3.1 documentation for versioned v1 endpoints."""
    return jsonify({
        "openapi": "3.1.0",
        "info": {
            "title": "Autolysis SaaS API",
            "version": "1.0.0",
            "description": "Versioned API for automated EDA workspaces, retention controls, API keys, usage quotas, and audit logs.",
        },
        "components": {
            "securitySchemes": {
                "BearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": "Firebase ID token or scoped Autolysis API key (`auto_...`).",
                }
            }
        },
        "security": [{"BearerAuth": []}],
        "paths": {
            "/api/v1/workspaces": {
                "get": {"summary": "List user workspaces"},
                "post": {"summary": "Create a workspace"},
            },
            "/api/v1/workspaces/{workspace_id}/members": {
                "get": {"summary": "List workspace members"},
                "post": {"summary": "Invite or update workspace member role (UID fallback)"},
            },
            "/api/v1/workspaces/{workspace_id}/members/{user_id}": {
                "patch": {"summary": "Update workspace member role"},
                "delete": {"summary": "Remove workspace member or leave workspace"},
            },
            "/api/v1/workspaces/{workspace_id}/invites": {
                "get": {"summary": "List pending workspace invitations"},
                "post": {"summary": "Create email workspace invitation (zero enumeration)"},
            },
            "/api/v1/workspaces/{workspace_id}/invites/{invite_id}": {
                "delete": {"summary": "Revoke pending invitation"},
            },
            "/api/v1/invites/mine": {
                "get": {"summary": "List pending invitations for the signed-in verified email"},
            },
            "/api/v1/invites/accept": {
                "post": {"summary": "Explicitly accept a workspace invitation"},
            },
            "/api/v1/invites/{invite_id}/decline": {
                "post": {"summary": "Decline a pending workspace invitation"},
            },
            "/api/v1/workspaces/{workspace_id}/transfer": {
                "post": {"summary": "Transfer workspace ownership"},
            },
            "/api/v1/workspaces/{workspace_id}/retention": {
                "patch": {"summary": "Update data retention policy and region"},
            },
            "/api/v1/workspaces/{workspace_id}/reports": {
                "get": {"summary": "List opt-in saved workspace reports (keyset pagination, summary-only)"},
            },
            "/api/v1/workspaces/{workspace_id}/metrics/validate": {
                "post": {"summary": "Validate KPI formula SQL expression syntax"},
            },
            "/api/v1/api-keys": {
                "get": {"summary": "List scoped API keys"},
                "post": {"summary": "Create a scoped API key"},
            },
            "/api/v1/api-keys/{key_id}": {
                "delete": {"summary": "Revoke an API key"},
            },
            "/api/v1/reports/{job_id}/revoke": {
                "post": {"summary": "Revoke report link and purge transient report payload"},
            },
            "/api/v1/usage": {
                "get": {"summary": "Inspect monthly usage and tier quotas"},
            },
            "/api/v1/audit-logs": {
                "get": {"summary": "List user audit trail events"},
            },
            "/api/v1/account/data": {
                "delete": {"summary": "Delete all user workspaces, API keys, jobs, reports, and files"},
            },
            "/api/v1/billing/status": {
                "get": {"summary": "Inspect authoritative billing entitlement, catalog readiness, and credit ledger"},
            },
            "/api/v1/billing/orders": {
                "post": {"summary": "Create a one-time server-priced Razorpay Order (credits SKUs)"},
            },
            "/api/v1/billing/subscriptions": {
                "post": {"summary": "Create a recurring Razorpay Subscription (pro/team SKUs)"},
            },
            "/api/v1/billing/verify": {
                "post": {"summary": "Verify Checkout HMAC signature against server checkout ID & grant entitlement"},
            },
            "/api/v1/billing/subscription/cancel": {
                "post": {"summary": "Cancel active subscription at end of current billing period"},
            },
            "/api/v1/webhooks/razorpay": {
                "post": {"summary": "Handle HMAC-verified Razorpay webhooks with replay protection"},
            },
            "/api/v1/connectors": {
                "get": {"summary": "List workspace read-only connectors (gated by ENABLE_CONNECTORS)"},
                "post": {"summary": "Save encrypted write-only connector credentials"},
            },
            "/api/v1/connectors/{conn_id}/test": {
                "post": {"summary": "Probe connector connectivity without returning raw rows"},
            },
            "/api/v1/connectors/{conn_id}/preview": {
                "post": {"summary": "Preview connector schema only (0 raw rows, Cache-Control: no-store)"},
            },
            "/api/v1/connectors/{conn_id}/analyze": {
                "post": {"summary": "Analyze a bounded read-only snapshot from a saved connector"},
            },
        },
    })


# ─────────────────────────────────────────────────────────────────────────────
# WORKSPACES, RBAC & RETENTION
# ─────────────────────────────────────────────────────────────────────────────

@api_v1_bp.route("/workspaces", methods=["GET"])
@require_auth
def list_workspaces():
    if not _has_scope("read:reports"):
        return jsonify({"error": "Insufficient API key scope."}), 403
    items = workspaces_repo.list_for_user(g.current_user["uid"])
    return jsonify({"workspaces": items})


@api_v1_bp.route("/workspaces", methods=["POST"])
@require_auth
def create_workspace():
    if not _has_scope("admin:workspaces"):
        return jsonify({"error": "Insufficient API key scope (requires admin:workspaces)."}), 403
    body = request.get_json(silent=True) or {}
    region = str(body.get("region") or "ap-southeast-1").strip()
    if region not in {"ap-southeast-1", "us-east-1", "eu-central-1"}:
        return jsonify({"error": "Unsupported region."}), 400
    try:
        # Derive plan_tier server-side; self-assigned upgrades are blocked until billing is live.
        ws = workspaces_repo.create_workspace(
            owner_id=g.current_user["uid"],
            name=body.get("name", ""),
            region=region,
            plan_tier="free",
            retention_days=body.get("retention_days", 30),
        )
        return jsonify({"workspace": ws}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_v1_bp.route("/workspaces/<ws_id>/members", methods=["GET"])
@require_auth
def list_workspace_members(ws_id: str):
    if not _has_scope("read:reports") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    try:
        items = workspaces_repo.list_members(ws_id, g.current_user["uid"])
        return jsonify({"members": items})
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403


@api_v1_bp.route("/workspaces/<ws_id>/members/<target_uid>", methods=["PATCH"])
@require_auth
def update_workspace_member(ws_id: str, target_uid: str):
    if not _has_scope("admin:workspaces") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    body = _json_dict()
    role = str(body.get("role") or "").strip().lower()
    try:
        res = workspaces_repo.update_member_role(ws_id, g.current_user["uid"], target_uid, role)
        return jsonify({"member": res})
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_v1_bp.route("/workspaces/<ws_id>/members/<target_uid>", methods=["DELETE"])
@require_auth
def remove_workspace_member(ws_id: str, target_uid: str):
    if not _has_scope("admin:workspaces") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    try:
        ok = workspaces_repo.remove_member(ws_id, g.current_user["uid"], target_uid)
        if not ok:
            return jsonify({"error": "Member not found."}), 404
        return jsonify({"status": "removed", "workspace_id": ws_id, "user_id": target_uid})
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409


@api_v1_bp.route("/workspaces/<ws_id>/invites", methods=["POST"])
@require_auth
def create_workspace_invite(ws_id: str):
    if not _has_scope("admin:workspaces") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    if g.current_user.get("auth_type") in {"api_key", "guest_demo"}:
        return jsonify({"error": "Team invitations require a signed-in user session."}), 403
    allowed, retry_after = _check_invite_rate_limit(g.current_user["uid"], ws_id)
    if not allowed:
        resp = jsonify({"error": "Invite rate limit exceeded. Please wait before sending more invitations."})
        resp.headers["Retry-After"] = str(retry_after)
        return resp, 429
    body = _json_dict()
    email = str(body.get("email") or "").strip()
    role = str(body.get("role") or "viewer").strip().lower()
    try:
        # Zero email enumeration: never look up whether email already exists in Firebase.
        invite, raw_token = invites_repo.create_invite(ws_id, g.current_user["uid"], email, role)
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    site_url = os.getenv("SITE_URL", request.host_url.rstrip("/")).rstrip("/")
    share_url = f"{site_url}/workspace?tab=team&invite_token={raw_token}"
    provider = os.getenv("EMAIL_PROVIDER", "web3forms").strip().lower() or "web3forms"
    delivery = "manual_link"
    if provider in {"resend", "brevo"}:
        html_body = render_invite_email_html(invite.get("workspace_name", "Workspace"), invite["role"], share_url)
        sent, _msg = send_transactional_email(
            invite["email_normalized"],
            f"You are invited to {invite.get('workspace_name', 'a workspace')} on Autolysis",
            html_body,
            text_body=f"Join {invite.get('workspace_name', 'Workspace')} as {invite['role']}: {share_url}",
        )
        if sent:
            delivery = "email_sent"

    resp_payload: dict = {"status": "pending", "invite": invite, "delivery": delivery}
    if delivery == "manual_link":
        resp_payload["share_url"] = share_url
    return jsonify(resp_payload), 202


@api_v1_bp.route("/workspaces/<ws_id>/invites", methods=["GET"])
@require_auth
def list_workspace_invites(ws_id: str):
    if not _has_scope("admin:workspaces") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    try:
        items = invites_repo.list_invites(ws_id, g.current_user["uid"])
        return jsonify({"invites": items})
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403


@api_v1_bp.route("/workspaces/<ws_id>/invites/<invite_id>", methods=["DELETE"])
@require_auth
def revoke_workspace_invite(ws_id: str, invite_id: str):
    if not _has_scope("admin:workspaces") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    try:
        ok = invites_repo.revoke_invite(ws_id, g.current_user["uid"], invite_id)
        if not ok:
            return jsonify({"error": "Invitation not found."}), 404
        return jsonify({"status": "revoked", "id": invite_id})
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403


@api_v1_bp.route("/invites/mine", methods=["GET"])
@require_auth
def list_my_invites():
    session_user, err_resp = _require_verified_user_session()
    if err_resp:
        return err_resp
    items = invites_repo.list_pending_for_email(session_user["email"])
    return jsonify({"invites": items})


@api_v1_bp.route("/invites/accept", methods=["POST"])
@require_auth
def accept_workspace_invite():
    session_user, err_resp = _require_verified_user_session()
    if err_resp:
        return err_resp
    body = _json_dict()
    raw_token = str(body.get("token") or "").strip() or None
    invite_id = str(body.get("invite_id") or "").strip() or None
    try:
        res = invites_repo.accept_invite(
            user_id=session_user["uid"],
            user_email=session_user["email"],
            raw_token=raw_token,
            invite_id=invite_id,
        )
        return jsonify(res), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403


@api_v1_bp.route("/invites/<invite_id>/decline", methods=["POST"])
@require_auth
def decline_workspace_invite(invite_id: str):
    session_user, err_resp = _require_verified_user_session()
    if err_resp:
        return err_resp
    ok = invites_repo.decline_invite(invite_id, session_user["uid"], session_user["email"])
    if not ok:
        return jsonify({"error": "Invitation not found."}), 404
    return jsonify({"status": "declined", "id": invite_id})


@api_v1_bp.route("/workspaces/<ws_id>/members", methods=["POST"])
@require_auth
def manage_workspace_member(ws_id: str):
    if not _has_scope("admin:workspaces") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    body = request.get_json(silent=True) or {}
    target_uid = (body.get("user_id") or "").strip()
    role = (body.get("role") or "viewer").strip().lower()
    if not target_uid:
        return jsonify({"error": "user_id is required."}), 400
    try:
        res = workspaces_repo.add_or_update_member(ws_id, g.current_user["uid"], target_uid, role)
        return jsonify({"member": res})
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_v1_bp.route("/workspaces/<ws_id>/transfer", methods=["POST"])
@require_auth
def transfer_workspace(ws_id: str):
    if not _has_scope("admin:workspaces") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    body = request.get_json(silent=True) or {}
    new_owner = (body.get("new_owner_id") or "").strip()
    if not new_owner:
        return jsonify({"error": "new_owner_id is required."}), 400
    try:
        res = workspaces_repo.transfer_ownership(ws_id, g.current_user["uid"], new_owner)
        return jsonify(res)
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404


@api_v1_bp.route("/workspaces/<ws_id>/retention", methods=["PATCH"])
@require_auth
def update_workspace_retention(ws_id: str):
    if not _has_scope("admin:workspaces") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    body = request.get_json(silent=True) or {}
    if "retention_days" not in body:
        return jsonify({"error": "retention_days is required."}), 400
    region = body.get("region")
    if region is not None and str(region).strip() not in {"ap-southeast-1", "us-east-1", "eu-central-1"}:
        return jsonify({"error": "Unsupported region."}), 400
    confirm_apply = bool(body.get("confirm_apply_existing", False))
    try:
        res = workspaces_repo.update_retention(
            ws_id,
            g.current_user["uid"],
            retention_days=int(body["retention_days"]),
            region=region,
            confirm_apply_existing=confirm_apply,
        )
        return jsonify(res)
    except RetentionConfirmRequired as exc:
        return jsonify({
            "error": str(exc),
            "requires_confirm": True,
            "affected_reports_count": exc.affected_count,
        }), 409
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid retention parameters: {exc}"}), 400


@api_v1_bp.route("/workspaces/<ws_id>/reports", methods=["GET"])
@require_auth
def list_workspace_reports_endpoint(ws_id: str):
    if not _has_scope("read:reports") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    if workspaces_repo.get_member_role(ws_id, g.current_user["uid"]) is None:
        return jsonify({"error": "Workspace not found."}), 404
    limit = request.args.get("limit", 20, type=int) or 20
    cursor = (request.args.get("cursor") or "").strip() or None
    items, next_cursor = db.list_workspace_reports(ws_id, limit=limit, cursor=cursor)
    return jsonify({"workspace_id": ws_id, "reports": items, "next_cursor": next_cursor})


@api_v1_bp.route("/workspaces/<ws_id>/metrics/validate", methods=["POST"])
@require_auth
def validate_workspace_metric_endpoint(ws_id: str):
    if not _has_scope("read:reports") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    if workspaces_repo.get_member_role(ws_id, g.current_user["uid"]) is None:
        return jsonify({"error": "Not a member of this workspace."}), 403
    body = _json_dict()
    formula = str(body.get("formula_sql") or "")
    try:
        normalized = validate_metric_expression(formula, max_length=240)
        return jsonify({"valid": True, "normalized": normalized})
    except ValueError as exc:
        return jsonify({"valid": False, "error": str(exc)}), 400


# ─────────────────────────────────────────────────────────────────────────────
# API KEYS, USAGE QUOTAS, AUDIT LOGS & DELETION
# ─────────────────────────────────────────────────────────────────────────────

@api_v1_bp.route("/api-keys", methods=["GET"])
@require_auth
def list_api_keys():
    if g.current_user.get("auth_type") == "api_key":
        return jsonify({"error": "Manage API keys using a signed-in user session."}), 403
    return jsonify({"api_keys": api_keys_repo.list_keys(g.current_user["uid"])})


@api_v1_bp.route("/api-keys", methods=["POST"])
@require_auth
def create_api_key():
    if g.current_user.get("auth_type") == "api_key":
        return jsonify({"error": "Manage API keys using a signed-in user session."}), 403
    body = request.get_json(silent=True) or {}
    try:
        record, raw_secret = api_keys_repo.create_key(
            owner_id=g.current_user["uid"],
            name=body.get("name", "Default Key"),
            scopes=body.get("scopes"),
            workspace_id=body.get("workspace_id"),
        )
        return jsonify({"api_key": record, "secret": raw_secret}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_v1_bp.route("/api-keys/<key_id>", methods=["DELETE"])
@require_auth
def revoke_api_key(key_id: str):
    if g.current_user.get("auth_type") == "api_key":
        return jsonify({"error": "Manage API keys using a signed-in user session."}), 403
    ok = api_keys_repo.revoke_key(key_id, g.current_user["uid"])
    if not ok:
        return jsonify({"error": "API key not found or already revoked."}), 404
    return jsonify({"status": "revoked", "id": key_id})


@api_v1_bp.route("/reports/<job_id>/revoke", methods=["POST"])
@require_auth
def revoke_report_endpoint(job_id: str):
    if not _has_scope("write:jobs"):
        return jsonify({"error": "Insufficient API key scope."}), 403
    user = g.current_user
    _, status, err = authorize_report_access(job_id, user, min_role="admin", kind="report", allow_creator=True)
    if status != 200:
        return jsonify({"error": err}), status
    ok = revoke_report(job_id, user["uid"], user=user)
    if not ok:
        return jsonify({"error": "Report not found."}), 404
    return jsonify({"status": "revoked", "job_id": job_id})


@api_v1_bp.route("/usage", methods=["GET"])
@require_auth
def get_usage():
    if not _has_scope("read:reports"):
        return jsonify({"error": "Insufficient API key scope."}), 403
    uid = g.current_user["uid"]
    # Always derive authoritative plan entitlement server-side; ignore ?tier= spoofing.
    ent = billing_repo.get_entitlement(uid)
    summary = usage_repo.get_usage_summary(uid, plan_tier=ent["plan_tier"])
    summary["report_credits_balance"] = ent["report_credits_balance"]
    summary["report_credits_ledger"] = billing_repo.get_credit_ledger(uid, limit=20)
    summary["unbranded_exports"] = bool(ent["unbranded_exports"])
    summary["subscription_status"] = ent["status"]
    summary["current_period_end"] = ent["current_period_end"]
    return jsonify(summary)


# ─────────────────────────────────────────────────────────────────────────────
# BILLING ORDERS, SUBSCRIPTIONS, VERIFY & RAZORPAY WEBHOOKS
# ─────────────────────────────────────────────────────────────────────────────

_GRANT_WEBHOOK_EVENTS = {"payment.captured", "order.paid", "subscription.charged"}
_SUB_STATUS_WEBHOOK_EVENTS = {
    "subscription.cancelled": "cancelled",
    "subscription.halted": "halted",
    "subscription.paused": "paused",
    "subscription.completed": "completed",
}


@api_v1_bp.route("/billing/status", methods=["GET"])
@require_auth
def get_billing_status():
    if g.current_user.get("auth_type") == "guest_demo":
        return jsonify({"error": "Sign in to view billing status."}), 403
    if not _has_scope("read:reports"):
        return jsonify({"error": "Insufficient API key scope."}), 403
    uid = g.current_user["uid"]
    return jsonify({
        "enabled": billing_enabled(),
        "entitlement": billing_repo.get_entitlement(uid),
        "catalog": billing_public_catalog(),
        "recent_ledger": billing_repo.get_credit_ledger(uid, limit=10),
    }), 200


@api_v1_bp.route("/billing/orders", methods=["POST"])
@require_auth
def create_billing_order():
    if g.current_user.get("auth_type") in {"api_key", "guest_demo"}:
        return jsonify({"error": "Billing checkout requires a signed-in user session."}), 403
    if not billing_enabled():
        return jsonify({"error": "Online checkout is currently disabled (BILLING_ENABLED=false)."}), 503
    body = _json_dict()
    sku = str(body.get("sku") or "").strip().lower()
    currency = str(body.get("currency") or "INR").strip().upper()
    if sku not in BILLING_SKUS:
        return jsonify({"error": f"Unknown SKU. Allowed: {', '.join(sorted(BILLING_SKUS))}."}), 400
    if BILLING_SKUS[sku]["kind"] != "credits":
        return jsonify({"error": f"SKU '{sku}' is a subscription — use /api/v1/billing/subscriptions."}), 400
    # Client-supplied amount/price/credits/plan_tier are intentionally ignored.
    try:
        order = RazorpayProvider().create_order(sku=sku, currency=currency, owner_id=g.current_user["uid"])
        billing_repo.record_checkout(
            checkout_id=order["order_id"],
            owner_id=g.current_user["uid"],
            provider="razorpay",
            kind="order",
            sku=sku,
            currency=order["currency"],
            amount=order["amount"],
        )
        return jsonify({"order": order}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503


@api_v1_bp.route("/billing/subscriptions", methods=["POST"])
@require_auth
def create_billing_subscription():
    if g.current_user.get("auth_type") in {"api_key", "guest_demo"}:
        return jsonify({"error": "Billing checkout requires a signed-in user session."}), 403
    if not billing_enabled():
        return jsonify({"error": "Online checkout is currently disabled (BILLING_ENABLED=false)."}), 503
    body = _json_dict()
    sku = str(body.get("sku") or "").strip().lower()
    currency = str(body.get("currency") or "INR").strip().upper()
    if sku not in BILLING_SKUS:
        return jsonify({"error": f"Unknown SKU. Allowed: {', '.join(sorted(BILLING_SKUS))}."}), 400
    if BILLING_SKUS[sku]["kind"] != "subscription":
        return jsonify({"error": f"SKU '{sku}' is a one-time order — use /api/v1/billing/orders."}), 400
    try:
        sub = RazorpayProvider().create_subscription(sku=sku, currency=currency, owner_id=g.current_user["uid"])
        billing_repo.record_checkout(
            checkout_id=sub["subscription_id"],
            owner_id=g.current_user["uid"],
            provider="razorpay",
            kind="subscription",
            sku=sku,
            currency=sub["currency"],
            amount=sub["amount"],
        )
        return jsonify({"subscription": sub}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503


@api_v1_bp.route("/billing/verify", methods=["POST"])
@require_auth
def verify_billing_checkout():
    """Verify Razorpay Checkout signature against server-stored checkout ID, confirm via REST, grant atomically."""
    if g.current_user.get("auth_type") in {"api_key", "guest_demo"}:
        return jsonify({"error": "Billing verification requires a signed-in user session."}), 403
    if not billing_enabled():
        return jsonify({"error": "Online checkout is currently disabled (BILLING_ENABLED=false)."}), 503
    uid = g.current_user["uid"]
    body = _json_dict()
    checkout_id = str(body.get("checkout_id") or "").strip()
    payment_id = str(body.get("razorpay_payment_id") or "").strip()
    signature = str(body.get("razorpay_signature") or "").strip()
    if not checkout_id or not payment_id or not signature:
        return jsonify({"error": "checkout_id, razorpay_payment_id, and razorpay_signature are required."}), 400

    checkout = billing_repo.get_checkout(checkout_id, uid)
    if not checkout:
        return jsonify({"error": "Checkout session not found."}), 404
    if checkout["status"] == "verified":
        return jsonify({
            "status": "already_verified",
            "granted": False,
            "entitlement": billing_repo.get_entitlement(uid),
        }), 200

    provider = RazorpayProvider()
    # Always verify against the SERVER-stored checkout["id"], never browser-supplied order/subscription ID.
    if checkout["kind"] == "order":
        sig_ok = provider.verify_order_signature(checkout["id"], payment_id, signature)
    else:
        sig_ok = provider.verify_subscription_signature(payment_id, checkout["id"], signature)
    if not sig_ok:
        billing_repo.mark_checkout_status(checkout["id"], uid, "failed", payment_id=payment_id)
        return jsonify({"error": "Payment signature verification failed."}), 401

    try:
        payment = provider.fetch_payment(payment_id)
        sub_entity: dict = {}
        if checkout["kind"] == "order":
            if payment.get("status") != "captured":
                return jsonify({"error": f"Payment is not captured yet (status: {payment.get('status')})."}), 409
            if payment.get("order_id") != checkout["id"]:
                return jsonify({"error": "Payment does not belong to this order."}), 400
            if int(payment.get("amount") or -1) != int(checkout["amount"]) or str(payment.get("currency") or "").upper() != checkout["currency"]:
                return jsonify({"error": "Verified payment amount or currency mismatch."}), 400
        else:
            sub_entity = provider.fetch_subscription(checkout["id"])
            if sub_entity.get("status") not in {"active", "authenticated", "charged"}:
                return jsonify({"error": f"Subscription is not active yet (status: {sub_entity.get('status')})."}), 409
            expected_plan = get_razorpay_plan_id(checkout["sku"], checkout["currency"])
            if expected_plan and sub_entity.get("plan_id") and sub_entity.get("plan_id") != expected_plan:
                return jsonify({"error": "Subscription plan mismatch."}), 400
            if payment.get("status") not in {"captured", "authorized"}:
                return jsonify({"error": f"Subscription payment is not confirmed (status: {payment.get('status')})."}), 409
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503

    payload_hash = hashlib.sha256(f"{checkout['id']}|{payment_id}|{signature}".encode("utf-8")).hexdigest()
    grant_res = billing_repo.record_payment_event_and_grant(
        provider="razorpay",
        event_id=f"verify:{payment_id}",
        owner_id=uid,
        sku=checkout["sku"],
        payload_hash=payload_hash,
        payment_ref=payment_id,
        provider_customer_id=payment.get("customer_id") or sub_entity.get("customer_id"),
        provider_sub_id=checkout["id"] if checkout["kind"] == "subscription" else None,
    )
    billing_repo.mark_checkout_status(checkout["id"], uid, "verified", payment_id=payment_id)
    return jsonify({
        **grant_res,
        "entitlement": billing_repo.get_entitlement(uid),
    }), 200


@api_v1_bp.route("/billing/subscription/cancel", methods=["POST"])
@require_auth
def cancel_billing_subscription():
    if g.current_user.get("auth_type") in {"api_key", "guest_demo"}:
        return jsonify({"error": "Subscription management requires a signed-in user session."}), 403
    if not billing_enabled():
        return jsonify({"error": "Online checkout is currently disabled (BILLING_ENABLED=false)."}), 503
    uid = g.current_user["uid"]
    sub = billing_repo.get_active_subscription_record(uid)
    if not sub or not sub.get("provider_sub_id") or sub.get("status") != "active":
        return jsonify({"error": "No active recurring subscription found to cancel."}), 404
    try:
        RazorpayProvider().cancel_subscription(sub["provider_sub_id"], cancel_at_cycle_end=True)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    billing_repo.mark_subscription_status("cancel_at_period_end", owner_id=uid)
    audit_repo.log_event(
        uid, "billing.subscription_cancel_requested", "billing", sub["provider_sub_id"],
        metadata={"plan_tier": sub.get("plan_tier")},
    )
    return jsonify({
        "status": "cancel_at_period_end",
        "entitlement": billing_repo.get_entitlement(uid),
    }), 200


@api_v1_bp.route("/webhooks/razorpay", methods=["POST"])
def razorpay_webhook():
    if not billing_enabled():
        return jsonify({"error": "Billing webhooks are currently disabled (BILLING_ENABLED=false)."}), 503
    raw_body = request.get_data(cache=True) or b""
    sig = request.headers.get("X-Razorpay-Signature", "")
    if not verify_razorpay_webhook(raw_body, sig):
        return jsonify({"error": "Invalid webhook signature."}), 401

    payload = _json_dict()
    event_name = str(payload.get("event") or "").strip().lower()
    if event_name in _SUB_STATUS_WEBHOOK_EVENTS:
        inner = payload.get("payload") if isinstance(payload.get("payload"), dict) else {}
        s_entity = ((inner.get("subscription") or {}).get("entity") or {}) if isinstance(inner.get("subscription"), dict) else {}
        sub_id = str(s_entity.get("id") or "").strip()
        notes = s_entity.get("notes") if isinstance(s_entity.get("notes"), dict) else {}
        owner_id = str(notes.get("owner_id") or "").strip() or None
        if not sub_id and not owner_id:
            return jsonify({"status": "ignored", "event": event_name}), 200
        updated = billing_repo.mark_subscription_status(
            _SUB_STATUS_WEBHOOK_EVENTS[event_name],
            owner_id=owner_id,
            provider_sub_id=sub_id or None,
        )
        return jsonify({"status": "updated" if updated else "ignored", "event": event_name}), 200

    if event_name not in _GRANT_WEBHOOK_EVENTS:
        return jsonify({"status": "ignored", "event": event_name}), 200

    inner = payload.get("payload")
    if not isinstance(inner, dict):
        return jsonify({"error": "Invalid webhook payload envelope."}), 400
    p_entity = ((inner.get("payment") or {}).get("entity") or {}) if isinstance(inner.get("payment"), dict) else {}
    o_entity = ((inner.get("order") or {}).get("entity") or {}) if isinstance(inner.get("order"), dict) else {}
    s_entity = ((inner.get("subscription") or {}).get("entity") or {}) if isinstance(inner.get("subscription"), dict) else {}
    if not all(isinstance(x, dict) for x in (p_entity, o_entity, s_entity)):
        return jsonify({"error": "Invalid webhook entity structure."}), 400

    event_id = (
        request.headers.get("X-Razorpay-Event-Id")
        or str(payload.get("event_id") or "")
        or str(p_entity.get("id") or "")
    ).strip()
    if not event_id:
        return jsonify({"error": "Missing webhook event identifier."}), 400

    # Merge notes across entities so a partial dict never shadows owner_id/sku.
    notes: dict = {}
    for ent_obj in (o_entity, s_entity, p_entity):
        if isinstance(ent_obj.get("notes"), dict):
            notes.update(ent_obj["notes"])
    owner_id = str(notes.get("owner_id") or "").strip()
    sku = str(notes.get("sku") or "").strip().lower()
    if not owner_id or sku not in BILLING_SKUS:
        return jsonify({"error": "Webhook missing valid owner_id or sku metadata."}), 400

    item = BILLING_SKUS[sku]
    # Validate event kind & payment/order/subscription status strictly.
    if event_name in {"payment.captured", "order.paid"} and item["kind"] != "credits":
        return jsonify({"error": "Webhook event does not match SKU kind."}), 400
    if event_name == "subscription.charged" and item["kind"] != "subscription":
        return jsonify({"error": "Webhook event does not match subscription SKU."}), 400
    if event_name == "payment.captured" and p_entity.get("status") not in {"captured"}:
        return jsonify({"error": "Payment entity is not captured."}), 400
    if event_name == "order.paid" and o_entity.get("status") not in {"paid"}:
        return jsonify({"error": "Order entity is not paid."}), 400
    if event_name == "subscription.charged" and s_entity.get("status") not in {"active", "charged", "authenticated"}:
        return jsonify({"error": "Subscription entity is not active."}), 400

    # Validate paid amount & currency against server-side SKU catalog when present.
    primary_ent = p_entity if p_entity else (o_entity if o_entity else s_entity)
    if "amount" in primary_ent or "currency" in primary_ent:
        cur = str(primary_ent.get("currency") or "").strip().upper()
        expected_amt = item["amount_inr_paise"] if cur == "INR" else (item["amount_usd_cents"] if cur == "USD" else None)
        try:
            paid_amt = int(primary_ent.get("amount"))
        except (TypeError, ValueError):
            paid_amt = -1
        if expected_amt is None or paid_amt != expected_amt:
            return jsonify({"error": "Paid amount or currency does not match SKU catalog."}), 400

    # Prefer order_id/payment_id as paired-event deduplication reference (H1).
    payment_ref = str(
        p_entity.get("id")
        or o_entity.get("id")
        or (f"{s_entity.get('id')}:{payload.get('created_at', '')}" if s_entity.get("id") else "")
        or event_id
    ).strip()

    payload_hash = hashlib.sha256(raw_body).hexdigest()
    try:
        res = billing_repo.record_payment_event_and_grant(
            provider="razorpay",
            event_id=event_id,
            owner_id=owner_id,
            sku=sku,
            payload_hash=payload_hash,
            payment_ref=payment_ref,
            provider_customer_id=p_entity.get("customer_id") or s_entity.get("customer_id"),
            provider_sub_id=s_entity.get("id"),
        )
        return jsonify(res), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_v1_bp.route("/audit-logs", methods=["GET"])
@require_auth
def list_audit_logs():
    view = (request.args.get("view") or "personal").strip().lower()
    if view not in {"personal", "workspace"}:
        return jsonify({"error": "view must be 'personal' or 'workspace'."}), 400
    limit = request.args.get("limit", 50, type=int) or 50
    if view == "workspace":
        ws_id = (request.args.get("workspace_id") or "").strip()
        if not ws_id:
            return jsonify({"error": "workspace_id is required when view=workspace."}), 400
        if not _has_scope("admin:workspaces") or not _enforce_key_workspace(ws_id):
            return jsonify({"error": "Insufficient API key scope for workspace audit logs."}), 403
        role = workspaces_repo.get_member_role(ws_id, g.current_user["uid"])
        if role not in {"owner", "admin"}:
            return jsonify({"error": "Only workspace owners and admins can view workspace audit logs."}), 403
        events = audit_repo.list_events(g.current_user["uid"], limit=limit, view="workspace", workspace_id=ws_id)
        return jsonify({"view": "workspace", "workspace_id": ws_id, "events": events})
    if not _has_scope("read:reports"):
        return jsonify({"error": "Insufficient API key scope."}), 403
    events = audit_repo.list_events(g.current_user["uid"], limit=limit, view="personal")
    return jsonify({"view": "personal", "events": events})


@api_v1_bp.route("/account/data", methods=["DELETE"])
@require_auth
def delete_account_data():
    if g.current_user.get("auth_type") == "api_key":
        return jsonify({"error": "Full account deletion requires an authenticated user session."}), 403
    summary = delete_user_data(g.current_user["uid"])
    return jsonify({"status": "deleted", "summary": summary})


# ─────────────────────────────────────────────────────────────────────────────
# CONNECTORS & EXTERNAL SCHEDULED DIGEST WEBHOOK (Phase 5)
# ─────────────────────────────────────────────────────────────────────────────

@api_v1_bp.route("/connectors", methods=["GET"])
@require_auth
def list_connectors():
    if not connectors_enabled():
        return jsonify({
            "error": "Read-only connectors are currently disabled (ENABLE_CONNECTORS=false).",
            "enabled": False,
            "supported_kinds": ["google_sheets", "postgres_ro", "stripe_ro"],
        }), 503
    if not _has_scope("read:reports"):
        return jsonify({"error": "Insufficient API key scope."}), 403
    ws_id = (request.args.get("workspace_id") or "").strip()
    if ws_id:
        if not _enforce_key_workspace(ws_id):
            return jsonify({"error": "Insufficient API key scope."}), 403
        try:
            items = connectors_repo.list_connectors(ws_id, g.current_user["uid"])
            return jsonify({"enabled": True, "supported_kinds": ["google_sheets", "postgres_ro", "stripe_ro"], "connectors": items})
        except PermissionError as exc:
            return jsonify({"error": str(exc)}), 403
    return jsonify({
        "enabled": True,
        "supported_kinds": ["google_sheets", "postgres_ro", "stripe_ro"],
        "connectors": [],
    })


@api_v1_bp.route("/connectors", methods=["POST"])
@require_auth
def create_connector():
    if not connectors_enabled():
        return jsonify({"error": "Read-only connectors are disabled (ENABLE_CONNECTORS=false)."}), 503
    body = _json_dict()
    ws_id = str(body.get("workspace_id") or "").strip()
    if not ws_id or not _has_scope("write:jobs") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "workspace_id and write:jobs scope are required."}), 403
    raw_cred = body.get("credential")
    if not isinstance(raw_cred, str):
        return jsonify({"error": "credential must be a string."}), 400
    try:
        item = connectors_repo.create_connector(
            workspace_id=ws_id,
            actor_id=g.current_user["uid"],
            kind=body.get("kind", ""),
            label=body.get("label", ""),
            secret_value=raw_cred,
            config_meta=body.get("config_meta") if isinstance(body.get("config_meta"), dict) else {},
        )
        return jsonify({"connector": item}), 201
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"error": sanitize_connector_error(exc, secrets=[raw_cred])}), 400
    except RuntimeError as exc:
        # Fail closed when cryptography package or CONNECTOR_ENCRYPTION_KEYS/KMS config is absent.
        return jsonify({"error": sanitize_connector_error(exc, secrets=[raw_cred])}), 503


@api_v1_bp.route("/connectors/<conn_id>/test", methods=["POST"])
@require_auth
def test_connector_route(conn_id: str):
    if not connectors_enabled():
        return jsonify({"error": "Read-only connectors are disabled (ENABLE_CONNECTORS=false)."}), 503
    body = _json_dict()
    ws_id = str(body.get("workspace_id") or request.args.get("workspace_id") or "").strip()
    if not ws_id or not _has_scope("write:jobs") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "workspace_id and write:jobs scope are required."}), 403
    secret = ""
    try:
        conn_rec, secret = connectors_repo.get_connector_with_secret(
            ws_id, g.current_user["uid"], conn_id, min_role="editor"
        )
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404
    except RuntimeError as exc:
        return jsonify({"error": sanitize_connector_error(exc)}), 503

    try:
        result = run_connector_test(conn_rec, secret, timeout_seconds=10)
        persisted = connectors_repo.record_test_result(
            ws_id, conn_id, "ok" if result["ok"] else "error", actor_id=g.current_user["uid"]
        )
        return jsonify({**result, **persisted}), 200
    except Exception as exc:
        safe_err = sanitize_connector_error(exc, secrets=[secret])
        persisted = connectors_repo.record_test_result(
            ws_id, conn_id, "error", error_msg=safe_err, actor_id=g.current_user["uid"]
        )
        return jsonify({
            "ok": False,
            "status": "error",
            "warnings": [],
            "message": safe_err,
            **persisted,
        }), 400


@api_v1_bp.route("/connectors/<conn_id>/preview", methods=["POST"])
@require_auth
def preview_connector_route(conn_id: str):
    if not connectors_enabled():
        return jsonify({"error": "Read-only connectors are disabled (ENABLE_CONNECTORS=false)."}), 503
    body = _json_dict()
    ws_id = str(body.get("workspace_id") or request.args.get("workspace_id") or "").strip()
    if not ws_id or not _has_scope("write:jobs") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "workspace_id and write:jobs scope are required."}), 403
    secret = ""
    try:
        conn_rec, secret = connectors_repo.get_connector_with_secret(
            ws_id, g.current_user["uid"], conn_id, min_role="editor"
        )
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404
    except RuntimeError as exc:
        return jsonify({"error": sanitize_connector_error(exc)}), 503

    try:
        preview = run_connector_preview(conn_rec, secret, max_rows=50, timeout_seconds=10)
        resp = make_response(jsonify(preview), 200)
        resp.headers["Cache-Control"] = "no-store"
        return resp
    except Exception as exc:
        resp = make_response(jsonify({"error": sanitize_connector_error(exc, secrets=[secret])}), 400)
        resp.headers["Cache-Control"] = "no-store"
        return resp


@api_v1_bp.route("/connectors/<conn_id>/analyze", methods=["POST"])
@require_auth
def analyze_connector_route(conn_id: str):
    if not connectors_enabled():
        return jsonify({"error": "Read-only connectors are disabled (ENABLE_CONNECTORS=false)."}), 503
    body = _json_dict()
    ws_id = str(body.get("workspace_id") or request.args.get("workspace_id") or "").strip()
    if not ws_id or not _has_scope("write:jobs") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "workspace_id and write:jobs scope are required."}), 403
    secret = ""
    try:
        conn_rec, secret = connectors_repo.get_connector_with_secret(
            ws_id, g.current_user["uid"], conn_id, min_role="editor"
        )
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404
    except RuntimeError as exc:
        return jsonify({"error": sanitize_connector_error(exc)}), 503

    from jobs.job_queue import JobCapacityError, submit_job
    from models.repositories import WORKSPACE_REPORT_CAPS, effective_workspace_retention_days

    save_mode = "workspace" if str(body.get("save_mode") or "ephemeral").strip().lower() == "workspace" else "ephemeral"
    expires_at = None
    if save_mode == "workspace":
        ws = next((w for w in workspaces_repo.list_for_user(g.current_user["uid"]) if w["id"] == ws_id), None)
        if not ws:
            return jsonify({"error": "Workspace not found."}), 404
        plan_tier = str(ws.get("plan_tier") or "free")
        cap = WORKSPACE_REPORT_CAPS.get(plan_tier)
        if cap is not None and db.count_workspace_reports(ws_id) >= cap:
            return jsonify({"error": f"Workspace saved report cap reached ({cap}). Delete an old report or use ephemeral mode."}), 429
        eff_days = effective_workspace_retention_days(int(ws.get("retention_days") or 7), plan_tier)
        expires_at = datetime.now(timezone.utc) + timedelta(days=eff_days)

    job_id = str(uuid.uuid4())
    upload_folder = current_app.config.get("UPLOAD_FOLDER") or tempfile.gettempdir()
    file_path = ""
    warnings: list[str] = []
    try:
        file_path, filename, ext, warnings = write_connector_snapshot(
            conn_rec, secret, upload_folder, job_id, timeout_seconds=10
        )
        submit_job(
            file_path=file_path,
            filename=filename,
            file_ext=ext,
            enable_cleaning=bool(body.get("clean", False)),
            owner_id=g.current_user["uid"],
            job_id=job_id,
            workspace_id=ws_id if save_mode == "workspace" else None,
            save_mode=save_mode,
            apply_metrics=bool(body.get("apply_metrics", True)),
            expires_at=expires_at,
        )
        audit_repo.log_event(
            g.current_user["uid"], "connector.analyzed", "connector", conn_id,
            workspace_id=ws_id, metadata={"kind": conn_rec["kind"], "label": conn_rec["label"]},
        )
        return jsonify({
            "job_id": job_id,
            "workspace_id": ws_id,
            "save_mode": save_mode,
            "warnings": warnings,
        }), 202
    except JobCapacityError as exc:
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        resp = make_response(jsonify({"error": str(exc)}), 429)
        resp.headers["Retry-After"] = "15"
        return resp
    except Exception as exc:
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        return jsonify({"error": sanitize_connector_error(exc, secrets=[secret])}), 400


@api_v1_bp.route("/connectors/<conn_id>", methods=["DELETE"])
@require_auth
def delete_connector_route(conn_id: str):
    if not connectors_enabled():
        return jsonify({"error": "Read-only connectors are disabled (ENABLE_CONNECTORS=false)."}), 503
    ws_id = (request.args.get("workspace_id") or "").strip()
    if not ws_id or not _has_scope("write:jobs") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "workspace_id and write:jobs scope are required."}), 403
    try:
        ok = connectors_repo.delete_connector(ws_id, g.current_user["uid"], conn_id)
        if not ok:
            return jsonify({"error": "Connector not found."}), 404
        return jsonify({"status": "deleted", "id": conn_id})
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403


# ─────────────────────────────────────────────────────────────────────────────
# WORKSPACE SEMANTIC METRIC DICTIONARY (v3 Phase 3)
# ─────────────────────────────────────────────────────────────────────────────

@api_v1_bp.route("/workspaces/<ws_id>/metrics", methods=["GET"])
@require_auth
def list_workspace_metrics(ws_id: str):
    if not _has_scope("read:reports") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    try:
        items = metrics_repo.list_metrics(ws_id, g.current_user["uid"])
        return jsonify({"metrics": items})
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403


@api_v1_bp.route("/workspaces/<ws_id>/metrics", methods=["POST"])
@require_auth
def upsert_workspace_metric(ws_id: str):
    if not _has_scope("write:jobs") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    body = request.get_json(silent=True) or {}
    try:
        item = metrics_repo.upsert_metric(
            workspace_id=ws_id,
            actor_id=g.current_user["uid"],
            slug=body.get("slug", ""),
            label=body.get("label", ""),
            formula_sql=body.get("formula_sql", ""),
            description=body.get("description", ""),
            unit=body.get("unit", ""),
        )
        return jsonify({"metric": item}), 201
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_v1_bp.route("/workspaces/<ws_id>/metrics/<slug>", methods=["DELETE"])
@require_auth
def delete_workspace_metric(ws_id: str, slug: str):
    if not _has_scope("write:jobs") or not _enforce_key_workspace(ws_id):
        return jsonify({"error": "Insufficient API key scope."}), 403
    try:
        ok = metrics_repo.delete_metric(ws_id, g.current_user["uid"], slug)
        if not ok:
            return jsonify({"error": "Metric definition not found."}), 404
        return jsonify({"status": "deleted", "slug": slug})
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403


_IDEMPOTENCY_TTL_S = 86_400


def _claim_schedule_delivery(schedule_id: str, idem_key: str) -> str:
    """Atomically claim a delivery slot. Returns 'claimed' or 'duplicate'."""
    now = datetime.now(timezone.utc)
    expires = now + timedelta(seconds=_IDEMPOTENCY_TTL_S)
    pool = db._get_postgres_pool()
    if pool:
        try:
            with pool.connection() as conn:
                conn.execute("DELETE FROM autolysis_schedule_deliveries WHERE expires_at <= NOW()")
                cur = conn.execute(
                    """
                    INSERT INTO autolysis_schedule_deliveries
                        (schedule_id, idempotency_key, status, expires_at)
                    VALUES (%s, %s, 'in_flight', %s)
                    ON CONFLICT (schedule_id, idempotency_key) DO NOTHING
                    """,
                    (schedule_id, idem_key, expires),
                )
                return "claimed" if cur.rowcount == 1 else "duplicate"
        except Exception as exc:
            logger.warning("schedule_idempotency_pg_fallback", error=str(exc)[:120])

    redis_client = db._get_transient_redis()
    if redis_client:
        try:
            rkey = f"autolysis:schedule_idem:{schedule_id}:{idem_key}"
            ok = redis_client.set(rkey, "in_flight", nx=True, ex=_IDEMPOTENCY_TTL_S)
            return "claimed" if ok else "duplicate"
        except Exception as exc:
            logger.warning("schedule_idempotency_redis_fallback", error=str(exc)[:120])

    cache_key = f"{schedule_id}:{idem_key}"
    now_ts = time.time()
    with _IDEMPOTENCY_LOCK:
        stale = [k for k, ts in _SEEN_IDEMPOTENCY_KEYS.items() if now_ts - ts > _IDEMPOTENCY_TTL_S]
        for k in stale:
            _SEEN_IDEMPOTENCY_KEYS.pop(k, None)
        if cache_key in _SEEN_IDEMPOTENCY_KEYS:
            return "duplicate"
        if len(_SEEN_IDEMPOTENCY_KEYS) >= _MAX_IDEMPOTENCY_KEYS:
            oldest = sorted(_SEEN_IDEMPOTENCY_KEYS.items(), key=lambda kv: kv[1])[:1000]
            for k, _ in oldest:
                _SEEN_IDEMPOTENCY_KEYS.pop(k, None)
        _SEEN_IDEMPOTENCY_KEYS[cache_key] = now_ts
        return "claimed"


def _finalize_schedule_delivery(schedule_id: str, idem_key: str, delivered: bool) -> None:
    """Mark delivery 'sent' on success or release the lease on failure so retries succeed."""
    pool = db._get_postgres_pool()
    if pool:
        try:
            with pool.connection() as conn:
                if delivered:
                    conn.execute(
                        "UPDATE autolysis_schedule_deliveries SET status = 'sent', delivered_at = NOW() "
                        "WHERE schedule_id = %s AND idempotency_key = %s",
                        (schedule_id, idem_key),
                    )
                else:
                    conn.execute(
                        "DELETE FROM autolysis_schedule_deliveries "
                        "WHERE schedule_id = %s AND idempotency_key = %s AND status = 'in_flight'",
                        (schedule_id, idem_key),
                    )
            return
        except Exception as exc:
            logger.warning("schedule_idempotency_pg_finalize_failed", error=str(exc)[:120])

    redis_client = db._get_transient_redis()
    if redis_client:
        try:
            rkey = f"autolysis:schedule_idem:{schedule_id}:{idem_key}"
            if delivered:
                redis_client.set(rkey, "sent", ex=_IDEMPOTENCY_TTL_S)
            else:
                redis_client.delete(rkey)
            return
        except Exception as exc:
            logger.warning("schedule_idempotency_redis_finalize_failed", error=str(exc)[:120])

    cache_key = f"{schedule_id}:{idem_key}"
    with _IDEMPOTENCY_LOCK:
        if delivered:
            _SEEN_IDEMPOTENCY_KEYS[cache_key] = time.time()
        else:
            _SEEN_IDEMPOTENCY_KEYS.pop(cache_key, None)


@api_v1_bp.route("/schedules/<schedule_id>/trigger", methods=["POST"])
def trigger_scheduled_digest(schedule_id: str):
    """Trigger a scheduled digest from an external cron/GitHub Actions caller.

    Protected by HMAC-SHA256 signature, ±300s replay window, and persistent idempotency key.
    """
    raw_body = request.get_data(cache=True) or b""
    ok, err = _verify_schedule_hmac(
        raw_body,
        request.headers.get("X-Autolysis-Timestamp", ""),
        request.headers.get("X-Autolysis-Signature", ""),
    )
    if not ok:
        return jsonify({"error": err}), 401

    idem_key = (request.headers.get("X-Autolysis-Idempotency-Key") or "").strip()
    if not idem_key or len(idem_key) > 128:
        return jsonify({"error": "X-Autolysis-Idempotency-Key header is required."}), 400

    claim = _claim_schedule_delivery(schedule_id, idem_key)
    if claim == "duplicate":
        return jsonify({
            "status": "duplicate",
            "schedule_id": schedule_id,
            "delivered": False,
        }), 200

    body = request.get_json(silent=True) or {}
    recipient = str(body.get("recipient_email") or "digest@autolysis.local").strip()
    title = str(body.get("report_title") or f"Scheduled Digest ({schedule_id})").strip()[:120]
    summary = str(body.get("summary") or "Automated digest triggered successfully.").strip()[:1000]

    html_body = render_digest_email_html(title, summary)
    sent, msg = send_transactional_email(recipient, title, html_body, text_body=summary)
    _finalize_schedule_delivery(schedule_id, idem_key, delivered=sent)
    sched_ws_id = None
    pool = db._get_postgres_pool()
    if pool:
        try:
            with pool.connection() as conn:
                row = conn.execute("SELECT workspace_id FROM autolysis_schedules WHERE id = %s", (schedule_id,)).fetchone()
                if row:
                    sched_ws_id = row[0]
        except Exception:
            sched_ws_id = None
    audit_repo.log_event(
        actor_id=f"schedule:{schedule_id}",
        action="schedule.triggered",
        resource_type="schedule",
        resource_id=schedule_id,
        workspace_id=sched_ws_id,
        metadata={"delivered": sent, "idempotency_key": idem_key[:32]},
    )
    return jsonify({
        "status": "triggered",
        "schedule_id": schedule_id,
        "delivered": sent,
        "message": msg,
    }), 200
