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
import threading
import time

from flask import Blueprint, g, jsonify, request
import structlog

from models import db
from models.repositories import (
    workspaces_repo,
    api_keys_repo,
    audit_repo,
    usage_repo,
    metrics_repo,
    connectors_repo,
    billing_repo,
    revoke_report,
    delete_user_data,
)
from services.auth import require_auth
from services.billing.base import BILLING_SKUS, billing_enabled
from services.billing.razorpay_provider import RazorpayProvider, verify_razorpay_webhook
from services.connectors import connectors_enabled
from services.email_service import send_transactional_email, render_digest_email_html

logger = structlog.get_logger()

api_v1_bp = Blueprint("api_v1", __name__, url_prefix="/api/v1")

_WEBHOOK_REPLAY_WINDOW_S = 300
_IDEMPOTENCY_LOCK = threading.Lock()
_SEEN_IDEMPOTENCY_KEYS: dict[str, float] = {}


def reset_schedule_idempotency() -> None:
    """Clear in-memory schedule webhook idempotency cache (used by tests)."""
    with _IDEMPOTENCY_LOCK:
        _SEEN_IDEMPOTENCY_KEYS.clear()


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
                "post": {"summary": "Invite or update workspace member role"},
            },
            "/api/v1/workspaces/{workspace_id}/transfer": {
                "post": {"summary": "Transfer workspace ownership"},
            },
            "/api/v1/workspaces/{workspace_id}/retention": {
                "patch": {"summary": "Update data retention policy and region"},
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
            "/api/v1/billing/orders": {
                "post": {"summary": "Create a server-priced billing order (gated by BILLING_ENABLED)"},
            },
            "/api/v1/webhooks/razorpay": {
                "post": {"summary": "Handle HMAC-verified Razorpay webhooks with replay protection"},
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
    try:
        res = workspaces_repo.update_retention(
            ws_id,
            g.current_user["uid"],
            retention_days=int(body["retention_days"]),
            region=region,
        )
        return jsonify(res)
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid retention parameters: {exc}"}), 400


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
    ok = revoke_report(job_id, g.current_user["uid"])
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
# BILLING ORDERS & RAZORPAY WEBHOOKS (v3 Phase 4, gated by BILLING_ENABLED=false)
# ─────────────────────────────────────────────────────────────────────────────

_GRANT_WEBHOOK_EVENTS = {"payment.captured", "order.paid", "subscription.charged"}


@api_v1_bp.route("/billing/orders", methods=["POST"])
@require_auth
def create_billing_order():
    if g.current_user.get("auth_type") == "api_key":
        return jsonify({"error": "Billing checkout requires a signed-in user session."}), 403
    if not billing_enabled():
        return jsonify({"error": "Online checkout is currently disabled (BILLING_ENABLED=false)."}), 503
    body = _json_dict()
    sku = str(body.get("sku") or "").strip().lower()
    currency = str(body.get("currency") or "INR").strip().upper()
    if sku not in BILLING_SKUS:
        return jsonify({"error": f"Unknown SKU. Allowed: {', '.join(sorted(BILLING_SKUS))}."}), 400
    # Client-supplied amount/price/credits/plan_tier are intentionally ignored.
    try:
        order = RazorpayProvider().create_order(sku=sku, currency=currency, owner_id=g.current_user["uid"])
        return jsonify({"order": order}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503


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
    if not _has_scope("read:reports"):
        return jsonify({"error": "Insufficient API key scope."}), 403
    limit = request.args.get("limit", 50, type=int)
    return jsonify({"events": audit_repo.list_events(g.current_user["uid"], limit=limit)})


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
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        # Fail closed when cryptography package or CONNECTOR_ENCRYPTION_KEY is absent.
        return jsonify({"error": str(exc)}), 503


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
    audit_repo.log_event(
        actor_id=f"schedule:{schedule_id}",
        action="schedule.triggered",
        resource_type="schedule",
        resource_id=schedule_id,
        metadata={"delivered": sent, "idempotency_key": idem_key[:32]},
    )
    return jsonify({
        "status": "triggered",
        "schedule_id": schedule_id,
        "delivered": sent,
        "message": msg,
    }), 200
