"""
models/repositories.py — Phase 3 Persistent SaaS Repositories

Implements workspace/team RBAC, scoped API keys, audit logging, usage/quota
tracking, and account/report deletion workflows behind clean interfaces.
Uses Neon Lakebase Postgres when `DATABASE_URL` is configured, with a full
in-memory fallback for zero-config local development and automated tests.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import uuid
import structlog

from models import db
from services.sql_validator import validate_metric_expression
from services.storage import storage_repo

logger = structlog.get_logger()

VALID_ROLES = {"owner", "admin", "editor", "viewer"}
VALID_REGIONS = {"ap-southeast-1", "us-east-1", "eu-central-1"}
VALID_SCOPES = {"read:reports", "write:jobs", "admin:workspaces"}
PLAN_LIMITS = {
    "free": {
        "label": "Local & Ephemeral",
        "monthly_jobs": 25,
        "retention_days": 0,
        "ephemeral_ttl_hours": 2,
        "price_usd_monthly": 0,
        "price_usd_annual_monthly": 0,
        "price_inr_range": "₹0",
        "seats_included": 1,
        "duckdb_wasm_sql": True,
        "watermarked_pdf": True,
        "unbranded_exports": False,
        "locales": 7,
        "zero_error_penalty": True,
    },
    "report_pack": {
        "label": "Report Pack Pass",
        "billing_cycle": "one_time",
        "credits": 5,
        "monthly_jobs": 5,
        "retention_days": 30,
        "price_usd_onetime": 8,
        "price_usd_label": "$7–$9",
        "price_usd_range": "$7–$9",
        "price_inr_label": "₹399–₹499",
        "price_inr_range": "₹399–₹499",
        "seats_included": 1,
        "duckdb_wasm_sql": True,
        "unbranded_exports": True,
        "locales": 7,
        "zero_error_penalty": True,
    },
    "pro": {
        "label": "Pro",
        "monthly_jobs": 250,
        "retention_days": 90,
        "price_usd_monthly": 9,
        "price_usd_annual_monthly": 7,
        "price_inr_range": "₹499–₹699/mo",
        "seats_included": 1,
        "duckdb_wasm_sql": True,
        "unbranded_exports": True,
        "multi_file_joins": True,
        "scheduled_refreshes": True,
        "locales": 7,
        "zero_error_penalty": True,
    },
    "team": {
        "label": "Team (5 seats flat)",
        "monthly_jobs": 1000,
        "retention_days": 365,
        "price_usd_monthly": 39,
        "price_usd_annual_monthly": 29,
        "price_usd_range": "$29–$49/mo",
        "seats_included": 5,
        "duckdb_wasm_sql": True,
        "shared_workspace": True,
        "rbac_audit_logs": True,
        "connectors": True,
        "vertex_zdr_option": True,
        "locales": 7,
        "zero_error_penalty": True,
    },
    "enterprise": {
        "label": "Enterprise",
        "monthly_jobs": None,
        "retention_days": 3650,
        "price_usd_monthly": None,
        "price_usd_annual_monthly": None,
        "seats_included": None,
        "zero_error_penalty": True,
    },
}

_MEM_LOCK = threading.RLock()
_MEM_STATE = {
    "workspaces": {},      # ws_id -> dict
    "members": {},         # (ws_id, user_id) -> dict
    "invites": {},         # inv_id -> dict
    "api_keys": {},        # key_id -> dict
    "audit_events": [],    # list[dict]
    "usage": {},           # (owner_id, period_ym) -> dict
    "metrics": {},         # (ws_id, slug) -> dict
    "connectors": {},      # conn_id -> dict
    "subscriptions": {},   # owner_id -> dict
    "credits_ledger": [],  # append-only list[dict]
    "payment_events": set(),  # set[(provider, event_id)]
    "billing_checkouts": {},  # checkout_id -> dict
    "revoked_reports": set(),
}


def reset_memory_repositories() -> None:
    """Reset in-memory repository state (used by unit tests)."""
    with _MEM_LOCK:
        _MEM_STATE["workspaces"].clear()
        _MEM_STATE["members"].clear()
        _MEM_STATE["invites"].clear()
        _MEM_STATE["api_keys"].clear()
        _MEM_STATE["audit_events"].clear()
        _MEM_STATE["usage"].clear()
        _MEM_STATE["metrics"].clear()
        _MEM_STATE["connectors"].clear()
        _MEM_STATE["subscriptions"].clear()
        _MEM_STATE["credits_ledger"].clear()
        _MEM_STATE["payment_events"].clear()
        _MEM_STATE["billing_checkouts"].clear()
        _MEM_STATE["revoked_reports"].clear()


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _period_ym(dt: datetime | None = None) -> str:
    dt = dt or _now_utc()
    return dt.strftime("%Y-%m")


def _hash_secret(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# WORKSPACE & TEAM RBAC REPOSITORY
# ─────────────────────────────────────────────────────────────────────────────

ROLE_RANK = {"viewer": 1, "editor": 2, "admin": 3, "owner": 4}
WORKSPACE_REPORT_CAPS = {
    "free": 20,
    "report_pack": 50,
    "pro": 250,
    "team": 1000,
    "enterprise": None,
}
FREE_BETA_MAX_WORKSPACE_RETENTION_DAYS = 7


class RetentionConfirmRequired(Exception):
    """Raised when shortening workspace retention would expire existing reports sooner."""
    def __init__(self, affected_count: int):
        super().__init__(
            f"Shortening retention will shorten expiry for {affected_count} existing report(s). Confirm to continue."
        )
        self.affected_count = affected_count


def effective_workspace_retention_days(requested_days: int, plan_tier: str) -> int:
    """Server-cap workspace retention to the authoritative plan tier limit."""
    req = max(1, min(3650, int(requested_days or 7)))
    tier = (plan_tier or "free").strip().lower()
    if tier == "free":
        billing_on = os.getenv("BILLING_ENABLED", "false").strip().lower() == "true"
        plan_cap = 1 if billing_on else FREE_BETA_MAX_WORKSPACE_RETENTION_DAYS
    else:
        plan_cap = int(PLAN_LIMITS.get(tier, PLAN_LIMITS["free"]).get("retention_days") or FREE_BETA_MAX_WORKSPACE_RETENTION_DAYS)
    return max(1, min(req, plan_cap))


class WorkspaceRepository:
    def create_workspace(
        self,
        owner_id: str,
        name: str,
        region: str = "ap-southeast-1",
        plan_tier: str = "free",
        retention_days: int = 30,
    ) -> dict:
        clean_name = (name or "").strip()[:100]
        if not clean_name:
            raise ValueError("Workspace name is required.")
        tier = plan_tier if plan_tier in PLAN_LIMITS else "free"
        days = max(1, min(3650, int(retention_days)))
        ws_id = f"ws_{uuid.uuid4().hex[:16]}"
        now = _now_utc()

        ws = {
            "id": ws_id,
            "name": clean_name,
            "owner_id": owner_id,
            "plan_tier": tier,
            "retention_days": days,
            "region": (region or "ap-southeast-1")[:40],
            "created_at": now.isoformat(),
            "role": "owner",
        }
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO autolysis_workspaces (id, name, owner_id, plan_tier, retention_days, region, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (ws_id, clean_name, owner_id, tier, days, ws["region"], now),
                )
                conn.execute(
                    """
                    INSERT INTO autolysis_workspace_members (workspace_id, user_id, role, invited_by, joined_at)
                    VALUES (%s, %s, 'owner', %s, %s)
                    """,
                    (ws_id, owner_id, owner_id, now),
                )
        else:
            with _MEM_LOCK:
                _MEM_STATE["workspaces"][ws_id] = dict(ws)
                _MEM_STATE["members"][(ws_id, owner_id)] = {
                    "workspace_id": ws_id,
                    "user_id": owner_id,
                    "role": "owner",
                    "invited_by": owner_id,
                    "joined_at": now.isoformat(),
                }

        AuditRepository().log_event(owner_id, "workspace.created", "workspace", ws_id, workspace_id=ws_id, metadata={"name": clean_name})
        return ws

    def list_for_user(self, user_id: str) -> list[dict]:
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT w.id, w.name, w.owner_id, w.plan_tier, w.retention_days, w.region, w.created_at, m.role
                    FROM autolysis_workspaces w
                    JOIN autolysis_workspace_members m ON m.workspace_id = w.id
                    WHERE m.user_id = %s
                    ORDER BY w.created_at DESC
                    """,
                    (user_id,),
                ).fetchall()
            return [
                {
                    "id": r[0], "name": r[1], "owner_id": r[2], "plan_tier": r[3],
                    "retention_days": r[4], "region": r[5],
                    "created_at": r[6].isoformat() if hasattr(r[6], "isoformat") else str(r[6]),
                    "role": r[7],
                }
                for r in rows
            ]
        with _MEM_LOCK:
            out = []
            for (ws_id, m_uid), member in _MEM_STATE["members"].items():
                if m_uid == user_id and ws_id in _MEM_STATE["workspaces"]:
                    ws = dict(_MEM_STATE["workspaces"][ws_id])
                    ws["role"] = member["role"]
                    out.append(ws)
            return out

    def get_member_role(self, workspace_id: str, user_id: str) -> str | None:
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                row = conn.execute(
                    "SELECT role FROM autolysis_workspace_members WHERE workspace_id = %s AND user_id = %s",
                    (workspace_id, user_id),
                ).fetchone()
            return row[0] if row else None
        with _MEM_LOCK:
            m = _MEM_STATE["members"].get((workspace_id, user_id))
            return m["role"] if m else None

    def add_or_update_member(self, workspace_id: str, actor_id: str, target_user_id: str, role: str) -> dict:
        if role not in VALID_ROLES or role == "owner":
            raise ValueError("Member role must be 'admin', 'editor', or 'viewer'.")
        actor_role = self.get_member_role(workspace_id, actor_id)
        if actor_role not in {"owner", "admin"}:
            raise PermissionError("Only workspace owners or admins can manage members.")
        target_current_role = self.get_member_role(workspace_id, target_user_id)
        if target_current_role == "owner":
            raise PermissionError("Cannot change workspace owner's role; use transfer ownership instead.")

        now = _now_utc()
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO autolysis_workspace_members (workspace_id, user_id, role, invited_by, joined_at)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (workspace_id, user_id) DO UPDATE SET role = EXCLUDED.role
                    """,
                    (workspace_id, target_user_id, role, actor_id, now),
                )
        else:
            with _MEM_LOCK:
                if workspace_id not in _MEM_STATE["workspaces"]:
                    raise LookupError("Workspace not found.")
                _MEM_STATE["members"][(workspace_id, target_user_id)] = {
                    "workspace_id": workspace_id,
                    "user_id": target_user_id,
                    "role": role,
                    "invited_by": actor_id,
                    "joined_at": now.isoformat(),
                }

        AuditRepository().log_event(
            actor_id, "member.updated", "workspace", workspace_id,
            workspace_id=workspace_id, metadata={"target_user_id": target_user_id, "role": role},
        )
        return {"workspace_id": workspace_id, "user_id": target_user_id, "role": role}

    def transfer_ownership(self, workspace_id: str, actor_id: str, new_owner_id: str) -> dict:
        if self.get_member_role(workspace_id, actor_id) != "owner":
            raise PermissionError("Only the current owner can transfer workspace ownership.")
        pool = db._get_postgres_pool()
        now = _now_utc()
        if pool:
            with pool.connection() as conn:
                conn.execute("UPDATE autolysis_workspaces SET owner_id = %s WHERE id = %s", (new_owner_id, workspace_id))
                conn.execute("UPDATE autolysis_workspace_members SET role = 'admin' WHERE workspace_id = %s AND user_id = %s", (workspace_id, actor_id))
                conn.execute(
                    """
                    INSERT INTO autolysis_workspace_members (workspace_id, user_id, role, invited_by, joined_at)
                    VALUES (%s, %s, 'owner', %s, %s)
                    ON CONFLICT (workspace_id, user_id) DO UPDATE SET role = 'owner'
                    """,
                    (workspace_id, new_owner_id, actor_id, now),
                )
        else:
            with _MEM_LOCK:
                ws = _MEM_STATE["workspaces"].get(workspace_id)
                if not ws:
                    raise LookupError("Workspace not found.")
                ws["owner_id"] = new_owner_id
                if (workspace_id, actor_id) in _MEM_STATE["members"]:
                    _MEM_STATE["members"][(workspace_id, actor_id)]["role"] = "admin"
                _MEM_STATE["members"][(workspace_id, new_owner_id)] = {
                    "workspace_id": workspace_id,
                    "user_id": new_owner_id,
                    "role": "owner",
                    "invited_by": actor_id,
                    "joined_at": now.isoformat(),
                }

        AuditRepository().log_event(
            actor_id, "workspace.ownership_transferred", "workspace", workspace_id,
            workspace_id=workspace_id, metadata={"new_owner_id": new_owner_id},
        )
        return {"workspace_id": workspace_id, "owner_id": new_owner_id}

    def update_retention(
        self,
        workspace_id: str,
        actor_id: str,
        retention_days: int,
        region: str | None = None,
        confirm_apply_existing: bool = False,
    ) -> dict:
        if self.get_member_role(workspace_id, actor_id) not in {"owner", "admin"}:
            raise PermissionError("Only workspace owners or admins can update retention policies.")
        days = max(1, min(3650, int(retention_days)))
        affected = 0
        prev_days = days
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                row = conn.execute(
                    "SELECT retention_days FROM autolysis_workspaces WHERE id = %s", (workspace_id,)
                ).fetchone()
                if not row:
                    raise LookupError("Workspace not found.")
                prev_days = int(row[0] or days)
        else:
            with _MEM_LOCK:
                ws = _MEM_STATE["workspaces"].get(workspace_id)
                if not ws:
                    raise LookupError("Workspace not found.")
                prev_days = int(ws.get("retention_days") or days)

        if days < prev_days:
            would_shorten = db.count_reports_shortened_by_retention(workspace_id, days)
            if would_shorten > 0 and not confirm_apply_existing:
                raise RetentionConfirmRequired(would_shorten)
            if would_shorten > 0:
                affected = db.shorten_workspace_reports_retention(workspace_id, days)

        if pool:
            with pool.connection() as conn:
                if region:
                    conn.execute(
                        "UPDATE autolysis_workspaces SET retention_days = %s, region = %s WHERE id = %s",
                        (days, region[:40], workspace_id),
                    )
                else:
                    conn.execute("UPDATE autolysis_workspaces SET retention_days = %s WHERE id = %s", (days, workspace_id))
        else:
            with _MEM_LOCK:
                ws = _MEM_STATE["workspaces"].get(workspace_id)
                if not ws:
                    raise LookupError("Workspace not found.")
                ws["retention_days"] = days
                if region:
                    ws["region"] = region[:40]
        AuditRepository().log_event(
            actor_id, "workspace.retention_updated", "workspace", workspace_id,
            workspace_id=workspace_id,
            metadata={"retention_days": days, "region": region, "affected_reports_count": affected},
        )
        return {
            "workspace_id": workspace_id,
            "retention_days": days,
            "region": region,
            "affected_reports_count": affected,
        }

    def list_members(self, workspace_id: str, actor_id: str) -> list[dict]:
        if self.get_member_role(workspace_id, actor_id) is None:
            raise PermissionError("Not a member of this workspace.")
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT user_id, role, invited_by, joined_at
                    FROM autolysis_workspace_members
                    WHERE workspace_id = %s
                    ORDER BY CASE role WHEN 'owner' THEN 0 WHEN 'admin' THEN 1 WHEN 'editor' THEN 2 ELSE 3 END, joined_at ASC
                    """,
                    (workspace_id,),
                ).fetchall()
            return [
                {
                    "workspace_id": workspace_id,
                    "user_id": r[0],
                    "role": r[1],
                    "invited_by": r[2],
                    "joined_at": r[3].isoformat() if hasattr(r[3], "isoformat") else str(r[3]),
                }
                for r in rows
            ]
        rank = {"owner": 0, "admin": 1, "editor": 2, "viewer": 3}
        with _MEM_LOCK:
            items = [
                dict(v) for (wid, _), v in _MEM_STATE["members"].items() if wid == workspace_id
            ]
        items.sort(key=lambda x: (rank.get(x.get("role", "viewer"), 9), x.get("joined_at", "")))
        return items

    def update_member_role(self, workspace_id: str, actor_id: str, target_user_id: str, role: str) -> dict:
        if role not in VALID_ROLES or role == "owner":
            raise ValueError("Member role must be 'admin', 'editor', or 'viewer'.")
        actor_role = self.get_member_role(workspace_id, actor_id)
        if actor_role not in {"owner", "admin"}:
            raise PermissionError("Only workspace owners or admins can update member roles.")
        target_role = self.get_member_role(workspace_id, target_user_id)
        if target_role is None:
            raise LookupError("Member not found in this workspace.")
        if target_role == "owner":
            raise PermissionError("Cannot change workspace owner's role; transfer ownership instead.")
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute(
                    "UPDATE autolysis_workspace_members SET role = %s WHERE workspace_id = %s AND user_id = %s",
                    (role, workspace_id, target_user_id),
                )
        else:
            with _MEM_LOCK:
                _MEM_STATE["members"][(workspace_id, target_user_id)]["role"] = role
        AuditRepository().log_event(
            actor_id, "member.updated", "workspace", workspace_id,
            workspace_id=workspace_id, metadata={"role": role},
        )
        return {"workspace_id": workspace_id, "user_id": target_user_id, "role": role}

    def remove_member(self, workspace_id: str, actor_id: str, target_user_id: str) -> bool:
        actor_role = self.get_member_role(workspace_id, actor_id)
        if actor_role is None:
            raise PermissionError("Not a member of this workspace.")
        if actor_id != target_user_id and actor_role not in {"owner", "admin"}:
            raise PermissionError("Only workspace owners or admins can remove other members.")
        target_role = self.get_member_role(workspace_id, target_user_id)
        if target_role is None:
            return False
        if target_role == "owner":
            raise RuntimeError("Transfer ownership before leaving or removing the workspace owner.")
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute(
                    "DELETE FROM autolysis_workspace_members WHERE workspace_id = %s AND user_id = %s",
                    (workspace_id, target_user_id),
                )
        else:
            with _MEM_LOCK:
                _MEM_STATE["members"].pop((workspace_id, target_user_id), None)
        AuditRepository().log_event(
            actor_id, "member.removed", "workspace", workspace_id,
            workspace_id=workspace_id, metadata={"role": target_role},
        )
        return True


# ─────────────────────────────────────────────────────────────────────────────
# WORKSPACE EMAIL INVITATIONS (Zero Enumeration, Hashed One-Time Tokens)
# ─────────────────────────────────────────────────────────────────────────────

_INVITE_EMAIL_RE = re.compile(r"^[^\s@\r\n]+@[^\s@\r\n]+\.[^\s@\r\n]+$")
_INVITE_TTL_DAYS = 7
_BETA_FREE_MAX_SEATS = 25


def _normalize_invite_email(raw_email: str) -> str:
    clean = str(raw_email or "").strip().lower()
    if not clean or len(clean) > 320 or not _INVITE_EMAIL_RE.match(clean):
        raise ValueError("Enter a valid email address.")
    return clean


def _public_invite(inv: dict, workspace_name: str | None = None) -> dict:
    out = {
        "id": inv["id"],
        "workspace_id": inv["workspace_id"],
        "email_normalized": inv["email_normalized"],
        "role": inv["role"],
        "status": inv["status"],
        "expires_at": inv["expires_at"],
        "created_at": inv["created_at"],
    }
    if workspace_name is not None:
        out["workspace_name"] = workspace_name
    return out


class InviteRepository:
    def _enforce_seat_limit(self, workspace_id: str, existing_pending_for_email: bool, conn=None) -> None:
        billing_on = os.getenv("BILLING_ENABLED", "false").strip().lower() == "true"
        limit = _BETA_FREE_MAX_SEATS
        if billing_on:
            tier = "free"
            if conn is not None:
                row = conn.execute("SELECT plan_tier FROM autolysis_workspaces WHERE id = %s", (workspace_id,)).fetchone()
                if row:
                    tier = row[0] or "free"
            else:
                with _MEM_LOCK:
                    ws = _MEM_STATE["workspaces"].get(workspace_id)
                    if ws:
                        tier = ws.get("plan_tier") or "free"
            seats = PLAN_LIMITS.get(tier, PLAN_LIMITS["free"]).get("seats_included")
            if seats is None:
                return
            limit = int(seats)

        if existing_pending_for_email:
            return
        now = _now_utc()
        if conn is not None:
            m_cnt = conn.execute("SELECT COUNT(*) FROM autolysis_workspace_members WHERE workspace_id = %s", (workspace_id,)).fetchone()[0]
            i_cnt = conn.execute(
                "SELECT COUNT(*) FROM autolysis_workspace_invites WHERE workspace_id = %s AND status = 'pending' AND expires_at > %s",
                (workspace_id, now),
            ).fetchone()[0]
            used = int(m_cnt) + int(i_cnt)
        else:
            with _MEM_LOCK:
                m_cnt = sum(1 for (wid, _) in _MEM_STATE["members"] if wid == workspace_id)
                i_cnt = sum(
                    1 for iv in _MEM_STATE["invites"].values()
                    if iv["workspace_id"] == workspace_id and iv["status"] == "pending"
                    and datetime.fromisoformat(iv["expires_at"]) > now
                )
                used = m_cnt + i_cnt
        if used >= limit:
            raise ValueError(f"Workspace seat limit reached ({used}/{limit}). Remove a member or upgrade your plan.")

    def create_invite(self, workspace_id: str, actor_id: str, email: str, role: str) -> tuple[dict, str]:
        actor_role = workspaces_repo.get_member_role(workspace_id, actor_id)
        if actor_role not in {"owner", "admin"}:
            raise PermissionError("Only workspace owners or admins can invite members.")
        clean_role = str(role or "viewer").strip().lower()
        if clean_role not in {"admin", "editor", "viewer"}:
            raise ValueError("Invite role must be 'admin', 'editor', or 'viewer'.")
        norm_email = _normalize_invite_email(email)
        email_hash = _hash_secret(norm_email)
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_secret(raw_token)
        now = _now_utc()
        expires = now + timedelta(days=_INVITE_TTL_DAYS)
        inv_id = f"inv_{uuid.uuid4().hex[:16]}"

        pool = db._get_postgres_pool()
        ws_name = "Workspace"
        if pool:
            with pool.connection() as conn:
                ws_row = conn.execute("SELECT name FROM autolysis_workspaces WHERE id = %s", (workspace_id,)).fetchone()
                if not ws_row:
                    raise LookupError("Workspace not found.")
                ws_name = ws_row[0]
                existing = conn.execute(
                    "SELECT id FROM autolysis_workspace_invites WHERE workspace_id = %s AND email_normalized = %s AND status = 'pending'",
                    (workspace_id, norm_email),
                ).fetchone()
                self._enforce_seat_limit(workspace_id, existing_pending_for_email=existing is not None, conn=conn)
                if existing:
                    inv_id = existing[0]
                    conn.execute(
                        """
                        UPDATE autolysis_workspace_invites
                        SET role = %s, token_hash = %s, invited_by = %s, expires_at = %s, created_at = %s
                        WHERE id = %s
                        """,
                        (clean_role, token_hash, actor_id, expires, now, inv_id),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO autolysis_workspace_invites
                            (id, workspace_id, email_normalized, email_hash, role, token_hash, invited_by, status, expires_at, created_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, 'pending', %s, %s)
                        """,
                        (inv_id, workspace_id, norm_email, email_hash, clean_role, token_hash, actor_id, expires, now),
                    )
        else:
            with _MEM_LOCK:
                ws = _MEM_STATE["workspaces"].get(workspace_id)
                if not ws:
                    raise LookupError("Workspace not found.")
                ws_name = ws["name"]
                existing = next(
                    (
                        iv for iv in _MEM_STATE["invites"].values()
                        if iv["workspace_id"] == workspace_id and iv["email_normalized"] == norm_email and iv["status"] == "pending"
                    ),
                    None,
                )
                self._enforce_seat_limit(workspace_id, existing_pending_for_email=existing is not None, conn=None)
                if existing:
                    inv_id = existing["id"]
                _MEM_STATE["invites"][inv_id] = {
                    "id": inv_id,
                    "workspace_id": workspace_id,
                    "email_normalized": norm_email,
                    "email_hash": email_hash,
                    "role": clean_role,
                    "token_hash": token_hash,
                    "invited_by": actor_id,
                    "status": "pending",
                    "expires_at": expires.isoformat(),
                    "created_at": now.isoformat(),
                    "accepted_by": None,
                    "accepted_at": None,
                }

        public = {
            "id": inv_id,
            "workspace_id": workspace_id,
            "workspace_name": ws_name,
            "email_normalized": norm_email,
            "role": clean_role,
            "status": "pending",
            "expires_at": expires.isoformat(),
            "created_at": now.isoformat(),
        }
        AuditRepository().log_event(
            actor_id, "invite.created", "invite", inv_id,
            workspace_id=workspace_id, metadata={"role": clean_role},
        )
        return public, raw_token

    def list_invites(self, workspace_id: str, actor_id: str) -> list[dict]:
        if workspaces_repo.get_member_role(workspace_id, actor_id) not in {"owner", "admin"}:
            raise PermissionError("Only workspace owners or admins can view workspace invitations.")
        now = _now_utc()
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT id, workspace_id, email_normalized, role, status, expires_at, created_at
                    FROM autolysis_workspace_invites
                    WHERE workspace_id = %s AND status = 'pending' AND expires_at > %s
                    ORDER BY created_at DESC
                    """,
                    (workspace_id, now),
                ).fetchall()
            return [
                {
                    "id": r[0], "workspace_id": r[1], "email_normalized": r[2], "role": r[3],
                    "status": r[4],
                    "expires_at": r[5].isoformat() if hasattr(r[5], "isoformat") else str(r[5]),
                    "created_at": r[6].isoformat() if hasattr(r[6], "isoformat") else str(r[6]),
                }
                for r in rows
            ]
        with _MEM_LOCK:
            return [
                _public_invite(iv)
                for iv in sorted(_MEM_STATE["invites"].values(), key=lambda x: x["created_at"], reverse=True)
                if iv["workspace_id"] == workspace_id
                and iv["status"] == "pending"
                and datetime.fromisoformat(iv["expires_at"]) > now
            ]

    def revoke_invite(self, workspace_id: str, actor_id: str, invite_id: str) -> bool:
        if workspaces_repo.get_member_role(workspace_id, actor_id) not in {"owner", "admin"}:
            raise PermissionError("Only workspace owners or admins can revoke invitations.")
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                cur = conn.execute(
                    "UPDATE autolysis_workspace_invites SET status = 'revoked' WHERE id = %s AND workspace_id = %s AND status = 'pending'",
                    (invite_id, workspace_id),
                )
                updated = cur.rowcount > 0
        else:
            with _MEM_LOCK:
                iv = _MEM_STATE["invites"].get(invite_id)
                updated = bool(iv and iv["workspace_id"] == workspace_id and iv["status"] == "pending")
                if updated:
                    iv["status"] = "revoked"
        if updated:
            AuditRepository().log_event(actor_id, "invite.revoked", "invite", invite_id, workspace_id=workspace_id)
        return updated

    def list_pending_for_email(self, email: str) -> list[dict]:
        norm_email = _normalize_invite_email(email)
        email_hash = _hash_secret(norm_email)
        now = _now_utc()
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT i.id, i.workspace_id, w.name, i.email_normalized, i.role, i.status, i.expires_at, i.created_at
                    FROM autolysis_workspace_invites i
                    JOIN autolysis_workspaces w ON w.id = i.workspace_id
                    WHERE i.email_hash = %s AND i.email_normalized = %s AND i.status = 'pending' AND i.expires_at > %s
                    ORDER BY i.created_at DESC
                    """,
                    (email_hash, norm_email, now),
                ).fetchall()
            return [
                {
                    "id": r[0], "workspace_id": r[1], "workspace_name": r[2], "email_normalized": r[3],
                    "role": r[4], "status": r[5],
                    "expires_at": r[6].isoformat() if hasattr(r[6], "isoformat") else str(r[6]),
                    "created_at": r[7].isoformat() if hasattr(r[7], "isoformat") else str(r[7]),
                }
                for r in rows
            ]
        with _MEM_LOCK:
            out = []
            for iv in _MEM_STATE["invites"].values():
                if (
                    iv["email_hash"] == email_hash
                    and iv["email_normalized"] == norm_email
                    and iv["status"] == "pending"
                    and datetime.fromisoformat(iv["expires_at"]) > now
                ):
                    ws = _MEM_STATE["workspaces"].get(iv["workspace_id"])
                    if ws:
                        out.append(_public_invite(iv, workspace_name=ws["name"]))
            out.sort(key=lambda x: x["created_at"], reverse=True)
            return out

    def accept_invite(
        self,
        user_id: str,
        user_email: str,
        raw_token: str | None = None,
        invite_id: str | None = None,
    ) -> dict:
        norm_email = _normalize_invite_email(user_email)
        if not raw_token and not invite_id:
            raise ValueError("Provide either an invitation token or invite_id.")
        now = _now_utc()
        token_hash = _hash_secret(raw_token.strip()) if raw_token else None

        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                if token_hash:
                    row = conn.execute(
                        """
                        UPDATE autolysis_workspace_invites
                        SET status = 'accepted', accepted_by = %s, accepted_at = %s
                        WHERE token_hash = %s AND status = 'pending' AND expires_at > %s AND email_normalized = %s
                        RETURNING id, workspace_id, role, invited_by
                        """,
                        (user_id, now, token_hash, now, norm_email),
                    ).fetchone()
                else:
                    row = conn.execute(
                        """
                        UPDATE autolysis_workspace_invites
                        SET status = 'accepted', accepted_by = %s, accepted_at = %s
                        WHERE id = %s AND status = 'pending' AND expires_at > %s AND email_normalized = %s
                        RETURNING id, workspace_id, role, invited_by
                        """,
                        (user_id, now, invite_id, now, norm_email),
                    ).fetchone()
                if not row:
                    raise PermissionError("Invitation is invalid, expired, revoked, or belongs to a different email address.")
                inv_id, ws_id, role, inv_by = row
                conn.execute(
                    """
                    INSERT INTO autolysis_workspace_members (workspace_id, user_id, role, invited_by, joined_at)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (workspace_id, user_id) DO NOTHING
                    """,
                    (ws_id, user_id, role, inv_by, now),
                )
        else:
            with _MEM_LOCK:
                target = None
                if token_hash:
                    for iv in _MEM_STATE["invites"].values():
                        if secrets.compare_digest(iv["token_hash"], token_hash):
                            target = iv
                            break
                else:
                    target = _MEM_STATE["invites"].get(invite_id)
                if (
                    not target
                    or target["status"] != "pending"
                    or datetime.fromisoformat(target["expires_at"]) <= now
                    or target["email_normalized"] != norm_email
                ):
                    raise PermissionError("Invitation is invalid, expired, revoked, or belongs to a different email address.")
                target["status"] = "accepted"
                target["accepted_by"] = user_id
                target["accepted_at"] = now.isoformat()
                inv_id, ws_id, role, inv_by = target["id"], target["workspace_id"], target["role"], target["invited_by"]
                if (ws_id, user_id) not in _MEM_STATE["members"]:
                    _MEM_STATE["members"][(ws_id, user_id)] = {
                        "workspace_id": ws_id,
                        "user_id": user_id,
                        "role": role,
                        "invited_by": inv_by,
                        "joined_at": now.isoformat(),
                    }

        AuditRepository().log_event(
            user_id, "invite.accepted", "invite", inv_id,
            workspace_id=ws_id, metadata={"role": role},
        )
        return {"invite_id": inv_id, "workspace_id": ws_id, "role": role, "status": "accepted"}

    def decline_invite(self, invite_id: str, user_id: str, user_email: str) -> bool:
        norm_email = _normalize_invite_email(user_email)
        pool = db._get_postgres_pool()
        ws_id = None
        if pool:
            with pool.connection() as conn:
                row = conn.execute(
                    """
                    UPDATE autolysis_workspace_invites
                    SET status = 'revoked'
                    WHERE id = %s AND email_normalized = %s AND status = 'pending'
                    RETURNING workspace_id
                    """,
                    (invite_id, norm_email),
                ).fetchone()
                updated = row is not None
                ws_id = row[0] if row else None
        else:
            with _MEM_LOCK:
                iv = _MEM_STATE["invites"].get(invite_id)
                updated = bool(iv and iv["status"] == "pending" and iv["email_normalized"] == norm_email)
                if updated:
                    iv["status"] = "revoked"
                    ws_id = iv["workspace_id"]
        if updated:
            AuditRepository().log_event(user_id, "invite.declined", "invite", invite_id, workspace_id=ws_id)
        return updated


# ─────────────────────────────────────────────────────────────────────────────
# SCOPED API KEY REPOSITORY
# ─────────────────────────────────────────────────────────────────────────────

class ApiKeyRepository:
    def create_key(
        self,
        owner_id: str,
        name: str,
        scopes: list[str] | None = None,
        workspace_id: str | None = None,
    ) -> tuple[dict, str]:
        clean_name = (name or "API Key").strip()[:80]
        clean_scopes = [s for s in (scopes or ["read:reports", "write:jobs"]) if s in VALID_SCOPES]
        if not clean_scopes:
            raise ValueError(f"Scopes must include at least one of: {', '.join(sorted(VALID_SCOPES))}")

        if workspace_id is not None:
            workspace_id = str(workspace_id).strip() or None
        if workspace_id and workspaces_repo.get_member_role(workspace_id, owner_id) not in {"owner", "admin"}:
            raise ValueError("API key workspace_id must reference a workspace where you are owner or admin.")

        prefix = secrets.token_hex(4)
        raw_secret = f"auto_{prefix}_{secrets.token_urlsafe(24)}"
        key_hash = _hash_secret(raw_secret)
        key_id = f"key_{uuid.uuid4().hex[:16]}"
        now = _now_utc()

        record = {
            "id": key_id,
            "owner_id": owner_id,
            "workspace_id": workspace_id,
            "name": clean_name,
            "key_prefix": f"auto_{prefix}",
            "scopes": clean_scopes,
            "created_at": now.isoformat(),
            "revoked_at": None,
            "last_used_at": None,
        }
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO autolysis_api_keys (id, owner_id, workspace_id, name, key_prefix, key_hash, scopes, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (key_id, owner_id, workspace_id, clean_name, record["key_prefix"], key_hash, json.dumps(clean_scopes), now),
                )
        else:
            with _MEM_LOCK:
                stored = dict(record)
                stored["key_hash"] = key_hash
                _MEM_STATE["api_keys"][key_id] = stored

        AuditRepository().log_event(owner_id, "api_key.created", "api_key", key_id, workspace_id=workspace_id)
        return record, raw_secret

    def verify_key(self, raw_secret: str) -> dict | None:
        if not raw_secret or not raw_secret.startswith("auto_"):
            return None
        key_hash = _hash_secret(raw_secret)
        now = _now_utc()
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                row = conn.execute(
                    """
                    SELECT id, owner_id, workspace_id, scopes
                    FROM autolysis_api_keys
                    WHERE key_hash = %s AND revoked_at IS NULL
                    """,
                    (key_hash,),
                ).fetchone()
                if not row:
                    return None
                conn.execute("UPDATE autolysis_api_keys SET last_used_at = %s WHERE id = %s", (now, row[0]))
                return {"id": row[0], "owner_id": row[1], "workspace_id": row[2], "scopes": row[3] or []}
        with _MEM_LOCK:
            for item in _MEM_STATE["api_keys"].values():
                if item.get("revoked_at") is None and secrets.compare_digest(item.get("key_hash", ""), key_hash):
                    item["last_used_at"] = now.isoformat()
                    return {k: v for k, v in item.items() if k != "key_hash"}
        return None

    def list_keys(self, owner_id: str) -> list[dict]:
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT id, owner_id, workspace_id, name, key_prefix, scopes, created_at, revoked_at, last_used_at
                    FROM autolysis_api_keys
                    WHERE owner_id = %s
                    ORDER BY created_at DESC
                    """,
                    (owner_id,),
                ).fetchall()
            return [
                {
                    "id": r[0], "owner_id": r[1], "workspace_id": r[2], "name": r[3],
                    "key_prefix": r[4], "scopes": r[5],
                    "created_at": r[6].isoformat() if r[6] else None,
                    "revoked_at": r[7].isoformat() if r[7] else None,
                    "last_used_at": r[8].isoformat() if r[8] else None,
                }
                for r in rows
            ]
        with _MEM_LOCK:
            return [
                {k: v for k, v in item.items() if k != "key_hash"}
                for item in _MEM_STATE["api_keys"].values()
                if item.get("owner_id") == owner_id
            ]

    def revoke_key(self, key_id: str, owner_id: str) -> bool:
        now = _now_utc()
        ws_id = None
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                row = conn.execute(
                    "UPDATE autolysis_api_keys SET revoked_at = %s WHERE id = %s AND owner_id = %s AND revoked_at IS NULL RETURNING workspace_id",
                    (now, key_id, owner_id),
                ).fetchone()
                updated = row is not None
                ws_id = row[0] if row else None
        else:
            with _MEM_LOCK:
                item = _MEM_STATE["api_keys"].get(key_id)
                updated = bool(item and item.get("owner_id") == owner_id and item.get("revoked_at") is None)
                if updated:
                    item["revoked_at"] = now.isoformat()
                    ws_id = item.get("workspace_id")
        if updated:
            AuditRepository().log_event(owner_id, "api_key.revoked", "api_key", key_id, workspace_id=ws_id)
        return updated


# ─────────────────────────────────────────────────────────────────────────────
# AUDIT & USAGE REPOSITORIES
# ─────────────────────────────────────────────────────────────────────────────

_WORKSPACE_AUDIT_ACTION_ALLOWLIST = frozenset({
    "workspace.created",
    "workspace.retention_updated",
    "workspace.ownership_transferred",
    "member.updated",
    "member.removed",
    "invite.created",
    "invite.accepted",
    "invite.revoked",
    "invite.declined",
    "api_key.created",
    "api_key.revoked",
    "metric.upserted",
    "metric.deleted",
    "connector.created",
    "connector.deleted",
    "connector.tested",
    "connector.analyzed",
    "report.revoked",
    "schedule.triggered",
})

_AUDIT_SAFE_META_KEYS = frozenset({
    "name", "role", "retention_days", "region", "kind", "label",
    "scopes", "delivered", "affected_reports_count", "status",
})


def _sanitize_workspace_audit_metadata(metadata: dict | None) -> dict:
    if not isinstance(metadata, dict):
        return {}
    clean: dict = {}
    for k, v in metadata.items():
        if k in _AUDIT_SAFE_META_KEYS:
            if isinstance(v, (bool, int, float)) or v is None:
                clean[k] = v
            elif isinstance(v, list):
                clean[k] = [str(item)[:48] for item in v[:10]]
            else:
                clean[k] = str(v)[:120]
    return clean


def _pseudonymize_actor(owner_id: str) -> str:
    pepper = (
        os.getenv("AUDIT_PSEUDONYM_PEPPER", "").strip()
        or os.getenv("SECRET_KEY", "").strip()
        or "autolysis-ephemeral-audit-pepper"
    )
    digest = hmac.new(pepper.encode("utf-8"), str(owner_id).encode("utf-8"), hashlib.sha256).hexdigest()[:16]
    return f"deleted_{digest}"

class AuditRepository:
    def log_event(
        self,
        actor_id: str,
        action: str,
        resource_type: str,
        resource_id: str,
        workspace_id: str | None = None,
        metadata: dict | None = None,
    ) -> dict:
        evt_id = f"evt_{uuid.uuid4().hex[:16]}"
        now = _now_utc()
        event = {
            "id": evt_id,
            "actor_id": actor_id,
            "workspace_id": workspace_id,
            "action": action,
            "resource_type": resource_type,
            "resource_id": resource_id,
            "metadata": metadata or {},
            "created_at": now.isoformat(),
        }
        pool = db._get_postgres_pool()
        if pool:
            try:
                with pool.connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO autolysis_audit_events (id, actor_id, workspace_id, action, resource_type, resource_id, metadata, created_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                        """,
                        (evt_id, actor_id, workspace_id, action, resource_type, resource_id, json.dumps(event["metadata"]), now),
                    )
            except Exception as exc:
                logger.warning("audit_log_postgres_skipped", error=str(exc)[:120])
        else:
            with _MEM_LOCK:
                _MEM_STATE["audit_events"].append(event)
                if len(_MEM_STATE["audit_events"]) > 1000:
                    del _MEM_STATE["audit_events"][:200]
        return event

    def list_events(
        self,
        actor_id: str,
        limit: int = 50,
        view: str = "personal",
        workspace_id: str | None = None,
    ) -> list[dict]:
        lim = max(1, min(200, int(limit)))
        if view == "workspace":
            if not workspace_id:
                raise ValueError("workspace_id is required when view=workspace.")
            allowed_actions = sorted(_WORKSPACE_AUDIT_ACTION_ALLOWLIST)
            pool = db._get_postgres_pool()
            if pool:
                with pool.connection() as conn:
                    rows = conn.execute(
                        """
                        SELECT id, actor_id, workspace_id, action, resource_type, resource_id, metadata, created_at
                        FROM autolysis_audit_events
                        WHERE workspace_id = %s AND action = ANY(%s)
                        ORDER BY created_at DESC
                        LIMIT %s
                        """,
                        (workspace_id, allowed_actions, lim),
                    ).fetchall()
                return [
                    {
                        "id": r[0], "actor_id": r[1], "workspace_id": r[2], "action": r[3],
                        "resource_type": r[4], "resource_id": r[5],
                        "metadata": _sanitize_workspace_audit_metadata(r[6]),
                        "created_at": r[7].isoformat() if hasattr(r[7], "isoformat") else str(r[7]),
                    }
                    for r in rows
                ]
            with _MEM_LOCK:
                matching = [
                    {**e, "metadata": _sanitize_workspace_audit_metadata(e.get("metadata"))}
                    for e in reversed(_MEM_STATE["audit_events"])
                    if e.get("workspace_id") == workspace_id and e.get("action") in _WORKSPACE_AUDIT_ACTION_ALLOWLIST
                ]
                return matching[:lim]

        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT id, actor_id, workspace_id, action, resource_type, resource_id, metadata, created_at
                    FROM autolysis_audit_events
                    WHERE actor_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (actor_id, lim),
                ).fetchall()
            return [
                {
                    "id": r[0], "actor_id": r[1], "workspace_id": r[2], "action": r[3],
                    "resource_type": r[4], "resource_id": r[5], "metadata": r[6],
                    "created_at": r[7].isoformat() if hasattr(r[7], "isoformat") else str(r[7]),
                }
                for r in rows
            ]
        with _MEM_LOCK:
            matching = [e for e in reversed(_MEM_STATE["audit_events"]) if e["actor_id"] == actor_id]
            return matching[:lim]


class UsageRepository:
    def record_job_usage(
        self,
        owner_id: str,
        workspace_id: str | None = None,
        llm_tokens: int = 0,
        storage_bytes: int = 0,
    ) -> dict:
        ym = _period_ym()
        now = _now_utc()
        pool = db._get_postgres_pool()
        if pool:
            rec_id = f"use_{uuid.uuid4().hex[:16]}"
            try:
                with pool.connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO autolysis_usage_records (id, owner_id, workspace_id, period_ym, jobs_count, llm_tokens, storage_bytes, updated_at)
                        VALUES (%s, %s, %s, %s, 1, %s, %s, %s)
                        ON CONFLICT (owner_id, period_ym) DO UPDATE SET
                            jobs_count = autolysis_usage_records.jobs_count + 1,
                            llm_tokens = autolysis_usage_records.llm_tokens + EXCLUDED.llm_tokens,
                            storage_bytes = autolysis_usage_records.storage_bytes + EXCLUDED.storage_bytes,
                            updated_at = EXCLUDED.updated_at
                        """,
                        (rec_id, owner_id, workspace_id, ym, int(llm_tokens), int(storage_bytes), now),
                    )
            except Exception as exc:
                logger.warning("usage_record_postgres_skipped", error=str(exc)[:120])
                return {"owner_id": owner_id, "period_ym": ym}
        else:
            with _MEM_LOCK:
                key = (owner_id, ym)
                cur = _MEM_STATE["usage"].setdefault(key, {
                    "owner_id": owner_id, "period_ym": ym, "jobs_count": 0, "llm_tokens": 0, "storage_bytes": 0,
                })
                cur["jobs_count"] += 1
                cur["llm_tokens"] += int(llm_tokens)
                cur["storage_bytes"] += int(storage_bytes)
                cur["updated_at"] = now.isoformat()
                return dict(cur)
        return self.get_usage_summary(owner_id)

    def record_ai_query_outcome(
        self,
        owner_id: str,
        success: bool,
        llm_tokens: int = 0,
    ) -> bool:
        """Meter AI queries with strict zero-error-penalty (failed queries debit 0)."""
        if not success:
            return False
        ym = _period_ym()
        now = _now_utc()
        pool = db._get_postgres_pool()
        if pool:
            rec_id = f"use_{uuid.uuid4().hex[:16]}"
            try:
                with pool.connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO autolysis_usage_records (id, owner_id, workspace_id, period_ym, jobs_count, llm_tokens, storage_bytes, updated_at)
                        VALUES (%s, %s, NULL, %s, 0, %s, 0, %s)
                        ON CONFLICT (owner_id, period_ym) DO UPDATE SET
                            llm_tokens = autolysis_usage_records.llm_tokens + EXCLUDED.llm_tokens,
                            updated_at = EXCLUDED.updated_at
                        """,
                        (rec_id, owner_id, ym, max(0, int(llm_tokens)), now),
                    )
            except Exception as exc:
                logger.warning("usage_ai_record_postgres_skipped", error=str(exc)[:120])
        else:
            with _MEM_LOCK:
                key = (owner_id, ym)
                cur = _MEM_STATE["usage"].setdefault(key, {
                    "owner_id": owner_id, "period_ym": ym, "jobs_count": 0, "llm_tokens": 0, "storage_bytes": 0,
                })
                cur["llm_tokens"] += max(0, int(llm_tokens))
                cur["updated_at"] = now.isoformat()
        return True

    def get_usage_summary(self, owner_id: str, plan_tier: str = "free") -> dict:
        ym = _period_ym()
        tier = plan_tier if plan_tier in PLAN_LIMITS else "free"
        limits = PLAN_LIMITS[tier]
        row_data = {"jobs_count": 0, "llm_tokens": 0, "storage_bytes": 0}
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                row = conn.execute(
                    "SELECT jobs_count, llm_tokens, storage_bytes FROM autolysis_usage_records WHERE owner_id = %s AND period_ym = %s",
                    (owner_id, ym),
                ).fetchone()
            if row:
                row_data = {"jobs_count": row[0], "llm_tokens": row[1], "storage_bytes": row[2]}
        else:
            with _MEM_LOCK:
                cur = _MEM_STATE["usage"].get((owner_id, ym))
                if cur:
                    row_data = {
                        "jobs_count": cur["jobs_count"],
                        "llm_tokens": cur["llm_tokens"],
                        "storage_bytes": cur["storage_bytes"],
                    }
        quota = limits["monthly_jobs"]
        return {
            "owner_id": owner_id,
            "period": ym,
            "plan_tier": tier,
            "limits": limits,
            "available_tiers": PLAN_LIMITS,
            "usage": row_data,
            "quota_remaining": (max(0, quota - row_data["jobs_count"]) if quota is not None else None),
            "zero_error_penalty": True,
            "billing_enabled": os.getenv("BILLING_ENABLED", "false").strip().lower() == "true",
        }


# ─────────────────────────────────────────────────────────────────────────────
# REVOCATION & DELETION WORKFLOWS
# ─────────────────────────────────────────────────────────────────────────────

def authorize_report_access(
    job_id: str,
    user: dict | None,
    min_role: str = "viewer",
    kind: str = "report",
    allow_creator: bool = False,
) -> tuple[dict | None, int, str]:
    """Centralized authorization helper for personal & opt-in workspace jobs/reports."""
    if not user or not user.get("uid"):
        return None, 401, "Authentication required."
    uid = user["uid"]
    bound_ws = user.get("workspace_id") if user.get("auth_type") == "api_key" else None
    rec = db.get_job(job_id) if kind == "job" else db.get_report_by_job(job_id)
    if not rec:
        return None, 404, "Job not found." if kind == "job" else "Report not found."

    ws_id = rec.get("workspace_id")
    owner_id = rec.get("owner_id")
    creator_id = rec.get("created_by") or owner_id

    if not ws_id:
        # Personal ephemeral record: workspace-bound API keys cannot escape here.
        if bound_ws:
            return None, 403, "API key is bound to a workspace and cannot access personal records."
        if owner_id != uid:
            return None, 404, "Job not found." if kind == "job" else "Report not found."
        return rec, 200, ""

    # Workspace record
    if bound_ws and bound_ws != ws_id:
        return None, 403, "API key is bound to a different workspace."
    if user.get("auth_type") == "guest_demo":
        return None, 403, "Guest demo sessions cannot access workspace records."
    if allow_creator and creator_id == uid:
        return rec, 200, ""
    member_role = workspaces_repo.get_member_role(ws_id, uid)
    if member_role is None:
        return None, 404, "Job not found." if kind == "job" else "Report not found."
    if ROLE_RANK.get(member_role, 0) < ROLE_RANK.get(min_role, 1):
        return None, 403, f"Requires workspace role '{min_role}' or higher."
    return rec, 200, ""


def revoke_report(job_id: str, owner_id: str, user: dict | None = None) -> bool:
    """Revoke report sharing/access for an owned report or by workspace owner/admin."""
    actor = user or {"uid": owner_id}
    report, status, _err = authorize_report_access(job_id, actor, min_role="admin", kind="report", allow_creator=True)
    if status != 200 or not report:
        return False
    share_token = report.get("share_token") or ""
    ws_id = report.get("workspace_id")
    pool = db._get_postgres_pool()
    if pool:
        with pool.connection() as conn:
            conn.execute("DELETE FROM autolysis_reports WHERE job_id = %s", (job_id,))
    else:
        db._mock_store.get("reports", {}).pop(job_id, None)
        if share_token:
            db._mock_store.get("tokens", {}).pop(share_token, None)
        client = db._get_transient_redis()
        if client:
            client.delete(db._key("reports", job_id))
            if share_token:
                client.delete(db._key("tokens", share_token))
    parquet_key = report.get("parquet_object_key") or f"reports/{job_id}.parquet"
    try:
        storage_repo.delete_object(parquet_key)
    except Exception as exc:
        logger.warning("storage_delete_failed", job_id=job_id, error=str(exc)[:120])
    AuditRepository().log_event(owner_id, "report.revoked", "report", job_id, workspace_id=ws_id)
    return True


def delete_user_data(owner_id: str) -> dict:
    """Delete all persistent and transient resources owned by `owner_id` (Postgres, Redis, memory, S3)."""
    deleted = {"workspaces": 0, "api_keys": 0, "jobs": 0, "reports": 0, "connectors": 0, "metrics": 0}
    pseudo_id = _pseudonymize_actor(owner_id)
    pg_job_ids: set[str] = set()
    pool = db._get_postgres_pool()
    if pool:
        with pool.connection() as conn:
            report_keys = conn.execute(
                "SELECT job_id, parquet_object_key FROM autolysis_reports WHERE owner_id = %s",
                (owner_id,),
            ).fetchall()
            job_rows = conn.execute(
                "SELECT id FROM autolysis_jobs WHERE owner_id = %s", (owner_id,)
            ).fetchall()
            pg_job_ids = {str(jid) for (jid,) in job_rows}
            r1 = conn.execute("DELETE FROM autolysis_reports WHERE owner_id = %s", (owner_id,))
            r2 = conn.execute("DELETE FROM autolysis_jobs WHERE owner_id = %s", (owner_id,))
            r3 = conn.execute("DELETE FROM autolysis_api_keys WHERE owner_id = %s", (owner_id,))
            r4 = conn.execute("DELETE FROM autolysis_workspaces WHERE owner_id = %s", (owner_id,))
            conn.execute("DELETE FROM autolysis_workspace_members WHERE user_id = %s", (owner_id,))
            conn.execute("DELETE FROM autolysis_usage_records WHERE owner_id = %s", (owner_id,))
            conn.execute("DELETE FROM autolysis_report_credits_ledger WHERE owner_id = %s", (owner_id,))
            conn.execute("DELETE FROM autolysis_billing_checkouts WHERE owner_id = %s", (owner_id,))
            conn.execute("DELETE FROM autolysis_subscriptions WHERE owner_id = %s", (owner_id,))
            r_conn = conn.execute("DELETE FROM autolysis_connectors WHERE owner_id = %s", (owner_id,))
            r_met = conn.execute("DELETE FROM autolysis_metric_definitions WHERE created_by = %s", (owner_id,))
            conn.execute("UPDATE autolysis_workspace_invites SET invited_by = %s WHERE invited_by = %s", (pseudo_id, owner_id))
            conn.execute("UPDATE autolysis_workspace_invites SET accepted_by = %s WHERE accepted_by = %s", (pseudo_id, owner_id))
            conn.execute("DELETE FROM autolysis_audit_events WHERE actor_id = %s AND workspace_id IS NULL", (owner_id,))
            conn.execute(
                """
                UPDATE autolysis_audit_events
                SET actor_id = %s,
                    metadata = COALESCE(metadata, '{}'::jsonb) - 'email' - 'recipient_email' - 'target_email' - 'email_normalized'
                WHERE actor_id = %s AND workspace_id IS NOT NULL
                """,
                (pseudo_id, owner_id),
            )
            deleted["reports"] = r1.rowcount
            deleted["jobs"] = r2.rowcount
            deleted["api_keys"] = r3.rowcount
            deleted["workspaces"] = r4.rowcount
            deleted["connectors"] = r_conn.rowcount
            deleted["metrics"] = r_met.rowcount
        keys_to_delete = {
            (row[1] or f"reports/{row[0]}.parquet") for row in report_keys
        } | {f"reports/{jid}.parquet" for jid in pg_job_ids}
        for obj_key in keys_to_delete:
            try:
                storage_repo.delete_object(obj_key)
            except Exception as exc:
                logger.warning("storage_delete_failed", key=obj_key, error=str(exc)[:120])
    else:
        reports_map = db._mock_store.get("reports", {})
        for jid in [k for k, v in reports_map.items() if v.get("owner_id") == owner_id]:
            rep = reports_map[jid]
            tok = rep.get("share_token")
            if tok:
                db._mock_store.get("tokens", {}).pop(tok, None)
            obj_key = rep.get("parquet_object_key") or f"reports/{jid}.parquet"
            reports_map.pop(jid, None)
            try:
                storage_repo.delete_object(obj_key)
            except Exception as exc:
                logger.warning("storage_delete_failed", key=obj_key, error=str(exc)[:120])
            deleted["reports"] += 1

        jobs_map = db._mock_store.get("jobs", {})
        for jid in [k for k, v in jobs_map.items() if v.get("owner_id") == owner_id]:
            jobs_map.pop(jid, None)
            deleted["jobs"] += 1

        with _MEM_LOCK:
            for kid in [k for k, v in _MEM_STATE["api_keys"].items() if v.get("owner_id") == owner_id]:
                _MEM_STATE["api_keys"].pop(kid, None)
                deleted["api_keys"] += 1
            owned_ws = [k for k, v in _MEM_STATE["workspaces"].items() if v.get("owner_id") == owner_id]
            for wsid in owned_ws:
                _MEM_STATE["workspaces"].pop(wsid, None)
                deleted["workspaces"] += 1
            for mkey in [k for k in _MEM_STATE["members"] if k[0] in owned_ws or k[1] == owner_id]:
                _MEM_STATE["members"].pop(mkey, None)
            for iid in [k for k, v in _MEM_STATE["invites"].items() if v.get("workspace_id") in owned_ws]:
                _MEM_STATE["invites"].pop(iid, None)
            for iv in _MEM_STATE["invites"].values():
                if iv.get("invited_by") == owner_id:
                    iv["invited_by"] = pseudo_id
                if iv.get("accepted_by") == owner_id:
                    iv["accepted_by"] = pseudo_id
            for ukey in [k for k in _MEM_STATE["usage"] if k[0] == owner_id]:
                _MEM_STATE["usage"].pop(ukey, None)
            _MEM_STATE["subscriptions"].pop(owner_id, None)
            for cid in [k for k, v in _MEM_STATE["billing_checkouts"].items() if v.get("owner_id") == owner_id]:
                _MEM_STATE["billing_checkouts"].pop(cid, None)
            _MEM_STATE["credits_ledger"] = [
                e for e in _MEM_STATE["credits_ledger"] if e.get("owner_id") != owner_id
            ]
            conn_ids = [
                cid for cid, cv in _MEM_STATE["connectors"].items()
                if cv.get("owner_id") == owner_id or cv.get("workspace_id") in owned_ws
            ]
            for cid in conn_ids:
                _MEM_STATE["connectors"].pop(cid, None)
            met_keys = [
                mk for mk, mv in _MEM_STATE["metrics"].items()
                if mv.get("created_by") == owner_id or mk[0] in owned_ws
            ]
            for mk in met_keys:
                _MEM_STATE["metrics"].pop(mk, None)
            kept_events = []
            for ev in _MEM_STATE["audit_events"]:
                if ev.get("actor_id") != owner_id:
                    kept_events.append(ev)
                elif ev.get("workspace_id") is not None:
                    meta = ev.get("metadata") if isinstance(ev.get("metadata"), dict) else {}
                    clean_meta = {
                        k: v for k, v in meta.items()
                        if k not in {"email", "recipient_email", "target_email", "email_normalized"}
                    }
                    kept_events.append({**ev, "actor_id": pseudo_id, "metadata": clean_meta})
            _MEM_STATE["audit_events"] = kept_events
            deleted["connectors"] = len(conn_ids)
            deleted["metrics"] = len(met_keys)

    # Always erase transient Redis records & queued upload blobs (even when Postgres is active).
    client = db._get_transient_redis()
    if client is None:
        deleted["redis_erased"] = True
    else:
        try:
            owned_job_ids: set[str] = set(pg_job_ids)
            for pattern, prefix, kind in (
                ("autolysis:phase1:reports:*", "autolysis:phase1:reports:", "reports"),
                ("autolysis:phase1:jobs:*", "autolysis:phase1:jobs:", "jobs"),
            ):
                batch: list[str] = []

                def _flush(keys: list[str], pfx: str = prefix, knd: str = kind) -> None:
                    if not keys:
                        return
                    values = client.mget(keys)
                    for rkey, raw in zip(keys, values):
                        if not raw:
                            continue
                        try:
                            rec = json.loads(raw)
                        except (TypeError, ValueError):
                            continue
                        if not isinstance(rec, dict) or rec.get("owner_id") != owner_id:
                            continue
                        jid = rkey.removeprefix(pfx)
                        owned_job_ids.add(jid)
                        client.delete(rkey)
                        if knd == "reports":
                            tok = rec.get("share_token")
                            if tok:
                                client.delete(db._key("tokens", tok))
                            obj_key = rec.get("parquet_object_key") or f"reports/{jid}.parquet"
                            try:
                                storage_repo.delete_object(obj_key)
                            except Exception as exc:
                                logger.warning("storage_delete_failed", key=obj_key, error=str(exc)[:120])
                            deleted["reports"] += 1
                        else:
                            deleted["jobs"] += 1

                for rkey in client.scan_iter(match=pattern, count=200):
                    batch.append(rkey)
                    if len(batch) >= 100:
                        _flush(batch)
                        batch.clear()
                _flush(batch)

            for jid in owned_job_ids:
                client.delete(f"autolysis:phase1:upload:{jid}")
            deleted["redis_erased"] = True
        except Exception as exc:
            logger.warning("redis_erasure_failed", error=str(exc)[:120])
            deleted["redis_erased"] = False

    AuditRepository().log_event(pseudo_id, "account.data_deleted", "user", pseudo_id, metadata=deleted)
    return deleted


workspaces_repo = WorkspaceRepository()
invites_repo = InviteRepository()
api_keys_repo = ApiKeyRepository()
audit_repo = AuditRepository()
usage_repo = UsageRepository()


# ─────────────────────────────────────────────────────────────────────────────
# SEMANTIC METRIC DICTIONARY & READ-ONLY CONNECTOR REPOSITORIES (v3 Phase 3)
# ─────────────────────────────────────────────────────────────────────────────

MAX_METRICS_PER_WORKSPACE = 25
VALID_CONNECTOR_KINDS = {"google_sheets", "postgres_ro", "stripe_ro"}
_METRIC_SLUG_RE = __import__("re").compile(r"^[a-z][a-z0-9_]{0,47}$")


def _strip_ctrl(val: str, max_len: int) -> str:
    return " ".join(str(val or "").replace("\x00", " ").split())[:max_len]


class MetricDictionaryRepository:
    def list_metrics(self, workspace_id: str, actor_id: str) -> list[dict]:
        if workspaces_repo.get_member_role(workspace_id, actor_id) is None:
            raise PermissionError("Not a member of this workspace.")
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT id, workspace_id, slug, label, formula_sql, description, unit, created_by, updated_at
                    FROM autolysis_metric_definitions
                    WHERE workspace_id = %s
                    ORDER BY slug ASC
                    """,
                    (workspace_id,),
                ).fetchall()
            return [
                {
                    "id": r[0], "workspace_id": r[1], "slug": r[2], "label": r[3],
                    "formula_sql": r[4], "description": r[5], "unit": r[6],
                    "created_by": r[7],
                    "updated_at": r[8].isoformat() if hasattr(r[8], "isoformat") else str(r[8]),
                }
                for r in rows
            ]
        with _MEM_LOCK:
            return sorted(
                [dict(v) for (wid, _), v in _MEM_STATE["metrics"].items() if wid == workspace_id],
                key=lambda x: x["slug"],
            )

    def upsert_metric(
        self,
        workspace_id: str,
        actor_id: str,
        slug: str,
        label: str,
        formula_sql: str,
        description: str = "",
        unit: str = "",
    ) -> dict:
        role = workspaces_repo.get_member_role(workspace_id, actor_id)
        if role not in {"owner", "admin", "editor"}:
            raise PermissionError("Only workspace owners, admins, or editors can modify KPI metrics.")
        clean_slug = str(slug or "").strip().lower()
        if not _METRIC_SLUG_RE.match(clean_slug):
            raise ValueError("slug must match ^[a-z][a-z0-9_]{0,47}$.")
        clean_label = _strip_ctrl(label, 80)
        clean_formula = _strip_ctrl(formula_sql, 240)
        clean_desc = _strip_ctrl(description, 200)
        clean_unit = _strip_ctrl(unit, 24)
        if not clean_label or not clean_formula:
            raise ValueError("label and formula_sql are required.")
        clean_formula = validate_metric_expression(clean_formula, max_length=240)

        existing = self.list_metrics(workspace_id, actor_id)
        if len(existing) >= MAX_METRICS_PER_WORKSPACE and not any(m["slug"] == clean_slug for m in existing):
            raise ValueError(f"Maximum of {MAX_METRICS_PER_WORKSPACE} metrics per workspace reached.")

        now = _now_utc()
        rec_id = f"met_{uuid.uuid4().hex[:16]}"
        record = {
            "id": rec_id,
            "workspace_id": workspace_id,
            "slug": clean_slug,
            "label": clean_label,
            "formula_sql": clean_formula,
            "description": clean_desc,
            "unit": clean_unit,
            "created_by": actor_id,
            "updated_at": now.isoformat(),
        }
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"metrics:{workspace_id}",))
                cnt_row = conn.execute(
                    "SELECT COUNT(*), BOOL_OR(slug = %s) FROM autolysis_metric_definitions WHERE workspace_id = %s",
                    (clean_slug, workspace_id),
                ).fetchone()
                if cnt_row and int(cnt_row[0] or 0) >= MAX_METRICS_PER_WORKSPACE and not cnt_row[1]:
                    raise ValueError(f"Maximum of {MAX_METRICS_PER_WORKSPACE} metrics per workspace reached.")
                row = conn.execute(
                    """
                    INSERT INTO autolysis_metric_definitions
                        (id, workspace_id, slug, label, formula_sql, description, unit, created_by, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (workspace_id, slug) DO UPDATE SET
                        label = EXCLUDED.label,
                        formula_sql = EXCLUDED.formula_sql,
                        description = EXCLUDED.description,
                        unit = EXCLUDED.unit,
                        updated_at = EXCLUDED.updated_at
                    RETURNING id, created_by, updated_at
                    """,
                    (rec_id, workspace_id, clean_slug, clean_label, clean_formula, clean_desc, clean_unit, actor_id, now),
                ).fetchone()
                if row:
                    record["id"] = row[0]
                    record["created_by"] = row[1]
                    record["updated_at"] = row[2].isoformat() if hasattr(row[2], "isoformat") else str(row[2])
        else:
            with _MEM_LOCK:
                existing_mem = [k for k in _MEM_STATE["metrics"] if k[0] == workspace_id]
                if len(existing_mem) >= MAX_METRICS_PER_WORKSPACE and (workspace_id, clean_slug) not in _MEM_STATE["metrics"]:
                    raise ValueError(f"Maximum of {MAX_METRICS_PER_WORKSPACE} metrics per workspace reached.")
                prev = _MEM_STATE["metrics"].get((workspace_id, clean_slug))
                if prev:
                    record["id"] = prev["id"]
                    record["created_by"] = prev["created_by"]
                _MEM_STATE["metrics"][(workspace_id, clean_slug)] = dict(record)
        audit_repo.log_event(
            actor_id, "metric.upserted", "metric", clean_slug,
            workspace_id=workspace_id, metadata={"label": clean_label},
        )
        return record

    def delete_metric(self, workspace_id: str, actor_id: str, slug: str) -> bool:
        role = workspaces_repo.get_member_role(workspace_id, actor_id)
        if role not in {"owner", "admin", "editor"}:
            raise PermissionError("Only workspace owners, admins, or editors can delete KPI metrics.")
        clean_slug = str(slug or "").strip().lower()
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                cur = conn.execute(
                    "DELETE FROM autolysis_metric_definitions WHERE workspace_id = %s AND slug = %s",
                    (workspace_id, clean_slug),
                )
                deleted = cur.rowcount > 0
        else:
            with _MEM_LOCK:
                deleted = _MEM_STATE["metrics"].pop((workspace_id, clean_slug), None) is not None
        if deleted:
            audit_repo.log_event(actor_id, "metric.deleted", "metric", clean_slug, workspace_id=workspace_id)
        return deleted


class ConnectorRepository:
    """Stores read-only connector metadata & KMS/MultiFernet-encrypted credentials (never echoed back)."""

    def list_connectors(self, workspace_id: str, actor_id: str) -> list[dict]:
        if workspaces_repo.get_member_role(workspace_id, actor_id) is None:
            raise PermissionError("Not a member of this workspace.")
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT id, workspace_id, owner_id, kind, label, config_meta, active, created_at,
                           last_tested_at, last_test_status, last_test_error
                    FROM autolysis_connectors
                    WHERE workspace_id = %s AND active = true
                    ORDER BY created_at DESC
                    """,
                    (workspace_id,),
                ).fetchall()
            return [
                {
                    "id": r[0], "workspace_id": r[1], "owner_id": r[2], "kind": r[3],
                    "label": r[4], "config_meta": r[5] or {}, "active": r[6],
                    "has_secret": True,
                    "created_at": r[7].isoformat() if hasattr(r[7], "isoformat") else str(r[7]),
                    "last_tested_at": r[8].isoformat() if r[8] and hasattr(r[8], "isoformat") else (str(r[8]) if r[8] else None),
                    "last_test_status": r[9],
                    "last_test_error": r[10],
                }
                for r in rows
            ]
        with _MEM_LOCK:
            out = []
            for v in _MEM_STATE["connectors"].values():
                if v.get("workspace_id") == workspace_id and v.get("active", True):
                    safe = {k: val for k, val in v.items() if k != "encrypted_secret"}
                    safe["has_secret"] = bool(v.get("encrypted_secret"))
                    safe.setdefault("last_tested_at", None)
                    safe.setdefault("last_test_status", None)
                    safe.setdefault("last_test_error", None)
                    out.append(safe)
            out.sort(key=lambda r: r.get("created_at") or "", reverse=True)
            return out

    def create_connector(
        self,
        workspace_id: str,
        actor_id: str,
        kind: str,
        label: str,
        secret_value: str,
        config_meta: dict | None = None,
    ) -> dict:
        import re as _re
        from urllib.parse import urlparse, parse_qs
        from services.connectors.base import encrypt_credential, validate_https_url, validate_safe_host
        from services.sql_validator import validate_readonly_sql

        role = workspaces_repo.get_member_role(workspace_id, actor_id)
        if role not in {"owner", "admin", "editor"}:
            raise PermissionError("Only workspace owners, admins, or editors can add connectors.")
        clean_kind = str(kind or "").strip().lower()
        if clean_kind not in VALID_CONNECTOR_KINDS:
            raise ValueError(f"Unsupported connector kind. Allowed: {', '.join(sorted(VALID_CONNECTOR_KINDS))}.")
        clean_label = _strip_ctrl(label, 80)
        if not isinstance(secret_value, str):
            raise ValueError("credential must be a string.")
        secret_clean = secret_value.strip()
        if not clean_label or not secret_clean:
            raise ValueError("label and credential are required.")
        if len(secret_clean.encode("utf-8")) > 4096:
            raise ValueError("credential exceeds maximum allowed length (4096 bytes).")

        # Strict per-kind SSRF / TLS / key-prefix validation before encryption.
        if clean_kind == "google_sheets":
            if secret_clean.startswith(("http://", "https://")):
                validate_https_url(
                    secret_clean,
                    allowed_hosts={"docs.google.com", "sheets.googleapis.com"},
                    resolve_dns=False,
                )
            elif not _re.match(r"^[A-Za-z0-9_-]{10,128}$", secret_clean):
                raise ValueError("Invalid Google Sheets URL or spreadsheet ID.")
        elif clean_kind == "postgres_ro":
            parsed = urlparse(secret_clean)
            if parsed.scheme not in {"postgres", "postgresql"} or not parsed.hostname:
                raise ValueError("Postgres connector requires a valid postgresql:// URI.")
            sslmode = (parse_qs(parsed.query).get("sslmode") or [""])[0].lower()
            if sslmode not in {"require", "verify-ca", "verify-full"}:
                raise ValueError("Postgres connector requires sslmode=require, verify-ca, or verify-full.")
            validate_safe_host(parsed.hostname, resolve_dns=False)
        elif clean_kind == "stripe_ro":
            if secret_clean.startswith("sk_"):
                raise ValueError("Secret keys (sk_...) are blocked. Use a restricted read-only key (rk_...).")
            if not _re.match(r"^rk_(test|live)_[A-Za-z0-9]{10,}$", secret_clean):
                raise ValueError("Stripe connector strictly requires a restricted read-only key (rk_ prefix: test or live).")

        safe_meta: dict = {}
        raw_meta = config_meta if isinstance(config_meta, dict) else {}
        if clean_kind == "google_sheets":
            if isinstance(raw_meta.get("range"), str) and raw_meta["range"].strip():
                safe_meta["range"] = _strip_ctrl(raw_meta["range"], 120)
            gid_val = str(raw_meta.get("gid") or "").strip()
            if gid_val.isdigit():
                safe_meta["gid"] = gid_val
        elif clean_kind == "postgres_ro":
            raw_sql = str(raw_meta.get("sql") or raw_meta.get("sql_preview") or "").strip()
            if raw_sql:
                if len(raw_sql) > 2000:
                    raise ValueError("Read-only SQL query must be 2000 characters or fewer.")
                validated_sql = validate_readonly_sql(raw_sql)
                safe_meta["sql"] = validated_sql
                safe_meta["sql_preview"] = _strip_ctrl(validated_sql, 180)
        elif clean_kind == "stripe_ro":
            res_name = str(raw_meta.get("resource") or "charges").strip().lower()
            if res_name not in {"charges", "invoices", "subscriptions", "customers", "balance_transactions"}:
                raise ValueError(f"Unsupported Stripe resource '{res_name}'.")
            safe_meta["resource"] = res_name

        encrypted = encrypt_credential(secret_clean, aad={"workspace_id": workspace_id, "kind": clean_kind})
        conn_id = f"con_{uuid.uuid4().hex[:16]}"
        now = _now_utc()
        record = {
            "id": conn_id,
            "workspace_id": workspace_id,
            "owner_id": actor_id,
            "kind": clean_kind,
            "label": clean_label,
            "config_meta": safe_meta,
            "encrypted_secret": encrypted,
            "active": True,
            "created_at": now.isoformat(),
            "last_tested_at": None,
            "last_test_status": None,
            "last_test_error": None,
        }
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO autolysis_connectors
                        (id, workspace_id, owner_id, kind, label, config_meta, encrypted_secret, active, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, true, %s)
                    """,
                    (conn_id, workspace_id, actor_id, clean_kind, clean_label, json.dumps(safe_meta), encrypted, now),
                )
        else:
            with _MEM_LOCK:
                _MEM_STATE["connectors"][conn_id] = dict(record)
        audit_repo.log_event(
            actor_id, "connector.created", "connector", conn_id,
            workspace_id=workspace_id, metadata={"kind": clean_kind, "label": clean_label},
        )
        safe = {k: v for k, v in record.items() if k != "encrypted_secret"}
        safe["has_secret"] = True
        return safe

    def get_connector_with_secret(
        self,
        workspace_id: str,
        actor_id: str,
        conn_id: str,
        min_role: str = "editor",
    ) -> tuple[dict, str]:
        """Internal helper: load & decrypt connector secret with RBAC + lazy key rotation/re-encrypt."""
        from services.connectors.base import decrypt_credential, encrypt_credential, needs_credential_reencrypt

        role = workspaces_repo.get_member_role(workspace_id, actor_id)
        if role is None:
            raise PermissionError("Not a member of this workspace.")
        if ROLE_RANK.get(role, 0) < ROLE_RANK.get(min_role, 2):
            raise PermissionError(f"Requires workspace role '{min_role}' or higher.")

        pool = db._get_postgres_pool()
        row_dict: dict | None = None
        enc_secret: str | None = None
        if pool:
            with pool.connection() as conn:
                row = conn.execute(
                    """
                    SELECT id, workspace_id, owner_id, kind, label, config_meta, encrypted_secret,
                           active, created_at, last_tested_at, last_test_status, last_test_error
                    FROM autolysis_connectors
                    WHERE id = %s AND workspace_id = %s AND active = true
                    """,
                    (conn_id, workspace_id),
                ).fetchone()
            if row:
                row_dict = {
                    "id": row[0], "workspace_id": row[1], "owner_id": row[2], "kind": row[3],
                    "label": row[4], "config_meta": row[5] or {}, "active": row[7], "has_secret": bool(row[6]),
                    "created_at": row[8].isoformat() if hasattr(row[8], "isoformat") else str(row[8]),
                    "last_tested_at": row[9].isoformat() if row[9] and hasattr(row[9], "isoformat") else (str(row[9]) if row[9] else None),
                    "last_test_status": row[10], "last_test_error": row[11],
                }
                enc_secret = row[6]
        else:
            with _MEM_LOCK:
                existing = _MEM_STATE["connectors"].get(conn_id)
                if existing and existing.get("workspace_id") == workspace_id and existing.get("active", True):
                    row_dict = {k: val for k, val in existing.items() if k != "encrypted_secret"}
                    row_dict["has_secret"] = bool(existing.get("encrypted_secret"))
                    enc_secret = existing.get("encrypted_secret")

        if not row_dict or not enc_secret:
            raise LookupError("Connector not found.")
        aad = {"workspace_id": workspace_id, "kind": row_dict["kind"]}
        secret = decrypt_credential(enc_secret, aad=aad)

        # Zero-downtime lazy re-encryption after MultiFernet rotation or Render -> OCI Vault migration.
        if needs_credential_reencrypt(enc_secret):
            try:
                new_enc = encrypt_credential(secret, aad=aad)
                if pool:
                    with pool.connection() as conn:
                        conn.execute(
                            "UPDATE autolysis_connectors SET encrypted_secret = %s WHERE id = %s AND workspace_id = %s",
                            (new_enc, conn_id, workspace_id),
                        )
                else:
                    with _MEM_LOCK:
                        if conn_id in _MEM_STATE["connectors"]:
                            _MEM_STATE["connectors"][conn_id]["encrypted_secret"] = new_enc
            except Exception as exc:
                logger.warning("connector_lazy_reencrypt_failed", conn_id=conn_id, error=str(exc)[:120])

        return row_dict, secret

    def record_test_result(
        self,
        workspace_id: str,
        conn_id: str,
        status: str,
        error_msg: str | None = None,
        actor_id: str | None = None,
    ) -> dict:
        from services.connectors.base import sanitize_connector_error

        clean_status = "ok" if status == "ok" else "error"
        clean_err = sanitize_connector_error(error_msg, max_len=240) if (clean_status == "error" and error_msg) else None
        now = _now_utc()
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute(
                    """
                    UPDATE autolysis_connectors
                    SET last_tested_at = %s, last_test_status = %s, last_test_error = %s
                    WHERE id = %s AND workspace_id = %s
                    """,
                    (now, clean_status, clean_err, conn_id, workspace_id),
                )
        else:
            with _MEM_LOCK:
                existing = _MEM_STATE["connectors"].get(conn_id)
                if existing and existing.get("workspace_id") == workspace_id:
                    existing["last_tested_at"] = now.isoformat()
                    existing["last_test_status"] = clean_status
                    existing["last_test_error"] = clean_err
        if actor_id:
            audit_repo.log_event(
                actor_id, "connector.tested", "connector", conn_id,
                workspace_id=workspace_id, metadata={"status": clean_status},
            )
        return {
            "last_tested_at": now.isoformat(),
            "last_test_status": clean_status,
            "last_test_error": clean_err,
        }

    def delete_connector(self, workspace_id: str, actor_id: str, conn_id: str) -> bool:
        role = workspaces_repo.get_member_role(workspace_id, actor_id)
        if role not in {"owner", "admin", "editor"}:
            raise PermissionError("Only workspace owners, admins, or editors can remove connectors.")
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                cur = conn.execute(
                    "DELETE FROM autolysis_connectors WHERE id = %s AND workspace_id = %s",
                    (conn_id, workspace_id),
                )
                deleted = cur.rowcount > 0
        else:
            with _MEM_LOCK:
                existing = _MEM_STATE["connectors"].get(conn_id)
                if existing and existing.get("workspace_id") == workspace_id:
                    _MEM_STATE["connectors"].pop(conn_id, None)
                    deleted = True
                else:
                    deleted = False
        if deleted:
            audit_repo.log_event(actor_id, "connector.deleted", "connector", conn_id, workspace_id=workspace_id)
        return deleted


metrics_repo = MetricDictionaryRepository()
connectors_repo = ConnectorRepository()


# ─────────────────────────────────────────────────────────────────────────────
# BILLING, ENTITLEMENTS & APPEND-ONLY REPORT CREDITS LEDGER (v3 Phase 4)
# ─────────────────────────────────────────────────────────────────────────────

from datetime import timedelta  # noqa: E402

_PAID_SUB_TIERS = {"pro", "team", "enterprise"}


def _parse_iso_dt(value) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class BillingRepository:
    """Authoritative subscriptions, payment replay guard, and atomic credits ledger."""

    def get_credit_balance(self, owner_id: str) -> int:
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                row = conn.execute(
                    "SELECT COALESCE(SUM(delta), 0) FROM autolysis_report_credits_ledger WHERE owner_id = %s",
                    (owner_id,),
                ).fetchone()
            return max(0, int(row[0] if row else 0))
        with _MEM_LOCK:
            total = sum(int(e["delta"]) for e in _MEM_STATE["credits_ledger"] if e["owner_id"] == owner_id)
            return max(0, total)

    def get_credit_ledger(self, owner_id: str, limit: int = 20) -> list[dict]:
        lim = max(1, min(100, int(limit)))
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT id, owner_id, delta, reason, job_id, payment_ref, created_at
                    FROM autolysis_report_credits_ledger
                    WHERE owner_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (owner_id, lim),
                ).fetchall()
            return [
                {
                    "id": r[0],
                    "owner_id": r[1],
                    "delta": int(r[2]),
                    "reason": r[3],
                    "job_id": r[4],
                    "payment_ref": r[5],
                    "created_at": r[6].isoformat() if hasattr(r[6], "isoformat") else str(r[6]),
                }
                for r in rows
            ]
        with _MEM_LOCK:
            items = [dict(e) for e in _MEM_STATE["credits_ledger"] if e["owner_id"] == owner_id]
            return list(reversed(items))[:lim]

    def get_entitlement(self, owner_id: str) -> dict:
        """Resolve authoritative tier & unbranded export eligibility from DB/ledger."""
        now = _now_utc()
        sub = None
        balance = 0
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                srow = conn.execute(
                    """
                    SELECT plan_tier, provider, status, current_period_end, provider_sub_id
                    FROM autolysis_subscriptions
                    WHERE owner_id = %s
                    """,
                    (owner_id,),
                ).fetchone()
                if srow:
                    sub = {
                        "plan_tier": srow[0],
                        "provider": srow[1],
                        "status": srow[2],
                        "current_period_end": srow[3],
                        "provider_sub_id": srow[4],
                    }
                brow = conn.execute(
                    "SELECT COALESCE(SUM(delta), 0) FROM autolysis_report_credits_ledger WHERE owner_id = %s",
                    (owner_id,),
                ).fetchone()
                balance = max(0, int(brow[0] if brow else 0))
        else:
            with _MEM_LOCK:
                raw_sub = _MEM_STATE["subscriptions"].get(owner_id)
                if raw_sub:
                    sub = dict(raw_sub)
                balance = max(
                    0,
                    sum(int(e["delta"]) for e in _MEM_STATE["credits_ledger"] if e["owner_id"] == owner_id),
                )

        if sub and sub.get("status") in {"active", "cancel_at_period_end"} and sub.get("plan_tier") in _PAID_SUB_TIERS:
            period_end = _parse_iso_dt(sub.get("current_period_end"))
            # Fail closed on missing or invalid subscription expiry dates.
            if period_end is not None and period_end > now:
                tier = sub["plan_tier"]
                canceling = sub.get("status") == "cancel_at_period_end"
                return {
                    "owner_id": owner_id,
                    "plan_tier": tier,
                    "status": "cancel_at_period_end" if canceling else "active",
                    "provider": sub.get("provider"),
                    "current_period_end": period_end.isoformat() if period_end else None,
                    "report_credits_balance": balance,
                    "unbranded_exports": True,
                    "retention_days": PLAN_LIMITS[tier]["retention_days"],
                    "has_active_subscription": True,
                    "cancel_at_period_end": canceling,
                    "can_cancel": bool(sub.get("provider_sub_id") and not canceling),
                }

        if balance > 0:
            return {
                "owner_id": owner_id,
                "plan_tier": "report_pack",
                "status": "credits_active",
                "provider": sub.get("provider") if sub else None,
                "current_period_end": None,
                "report_credits_balance": balance,
                "unbranded_exports": True,
                "retention_days": PLAN_LIMITS["report_pack"]["retention_days"],
                "has_active_subscription": False,
                "cancel_at_period_end": False,
                "can_cancel": False,
            }

        return {
            "owner_id": owner_id,
            "plan_tier": "free",
            "status": "free",
            "provider": None,
            "current_period_end": None,
            "report_credits_balance": 0,
            "unbranded_exports": False,
            "retention_days": PLAN_LIMITS["free"]["retention_days"],
            "has_active_subscription": False,
            "cancel_at_period_end": False,
            "can_cancel": False,
        }

    def record_checkout(
        self,
        checkout_id: str,
        owner_id: str,
        provider: str,
        kind: str,
        sku: str,
        currency: str,
        amount: int,
    ) -> dict:
        clean_id = _strip_ctrl(checkout_id, 128)
        clean_kind = "subscription" if kind == "subscription" else "order"
        now = _now_utc()
        rec = {
            "id": clean_id,
            "owner_id": owner_id,
            "provider": _strip_ctrl(provider, 32).lower(),
            "kind": clean_kind,
            "sku": _strip_ctrl(sku, 48).lower(),
            "currency": _strip_ctrl(currency, 8).upper(),
            "amount": int(amount),
            "status": "created",
            "payment_id": None,
            "created_at": now.isoformat(),
            "verified_at": None,
        }
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO autolysis_billing_checkouts
                        (id, owner_id, provider, kind, sku, currency, amount, status, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, 'created', %s)
                    """,
                    (clean_id, owner_id, rec["provider"], clean_kind, rec["sku"], rec["currency"], rec["amount"], now),
                )
        else:
            with _MEM_LOCK:
                _MEM_STATE["billing_checkouts"][clean_id] = dict(rec)
        return rec

    def get_checkout(self, checkout_id: str, owner_id: str) -> dict | None:
        clean_id = _strip_ctrl(checkout_id, 128)
        if not clean_id or not owner_id:
            return None
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                row = conn.execute(
                    """
                    SELECT id, owner_id, provider, kind, sku, currency, amount, status, payment_id, created_at, verified_at
                    FROM autolysis_billing_checkouts
                    WHERE id = %s AND owner_id = %s
                    """,
                    (clean_id, owner_id),
                ).fetchone()
            if not row:
                return None
            return {
                "id": row[0], "owner_id": row[1], "provider": row[2], "kind": row[3],
                "sku": row[4], "currency": row[5], "amount": int(row[6]), "status": row[7],
                "payment_id": row[8],
                "created_at": row[9].isoformat() if hasattr(row[9], "isoformat") else str(row[9]),
                "verified_at": row[10].isoformat() if row[10] and hasattr(row[10], "isoformat") else (str(row[10]) if row[10] else None),
            }
        with _MEM_LOCK:
            rec = _MEM_STATE["billing_checkouts"].get(clean_id)
            return dict(rec) if rec and rec.get("owner_id") == owner_id else None

    def mark_checkout_status(
        self,
        checkout_id: str,
        owner_id: str,
        status: str,
        payment_id: str | None = None,
    ) -> None:
        clean_status = status if status in {"created", "verified", "failed"} else "failed"
        now = _now_utc() if clean_status == "verified" else None
        clean_pid = _strip_ctrl(payment_id, 128) if payment_id else None
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute(
                    """
                    UPDATE autolysis_billing_checkouts
                    SET status = %s,
                        payment_id = COALESCE(%s, payment_id),
                        verified_at = COALESCE(%s, verified_at)
                    WHERE id = %s AND owner_id = %s
                    """,
                    (clean_status, clean_pid, now, checkout_id, owner_id),
                )
        else:
            with _MEM_LOCK:
                rec = _MEM_STATE["billing_checkouts"].get(checkout_id)
                if rec and rec.get("owner_id") == owner_id:
                    rec["status"] = clean_status
                    if clean_pid:
                        rec["payment_id"] = clean_pid
                    if now:
                        rec["verified_at"] = now.isoformat()

    def get_active_subscription_record(self, owner_id: str) -> dict | None:
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                row = conn.execute(
                    """
                    SELECT owner_id, plan_tier, provider, provider_sub_id, status, current_period_end
                    FROM autolysis_subscriptions
                    WHERE owner_id = %s
                    """,
                    (owner_id,),
                ).fetchone()
            if not row:
                return None
            return {
                "owner_id": row[0], "plan_tier": row[1], "provider": row[2],
                "provider_sub_id": row[3], "status": row[4],
                "current_period_end": row[5].isoformat() if row[5] and hasattr(row[5], "isoformat") else row[5],
            }
        with _MEM_LOCK:
            rec = _MEM_STATE["subscriptions"].get(owner_id)
            return dict(rec) if rec else None

    def mark_subscription_status(
        self,
        status: str,
        owner_id: str | None = None,
        provider_sub_id: str | None = None,
    ) -> bool:
        allowed = {"active", "cancel_at_period_end", "cancelled", "halted", "paused", "completed"}
        clean_status = status if status in allowed else "cancelled"
        now = _now_utc()
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                if owner_id:
                    row = conn.execute(
                        "SELECT current_period_end, owner_id FROM autolysis_subscriptions WHERE owner_id = %s",
                        (owner_id,),
                    ).fetchone()
                elif provider_sub_id:
                    row = conn.execute(
                        "SELECT current_period_end, owner_id FROM autolysis_subscriptions WHERE provider_sub_id = %s",
                        (provider_sub_id,),
                    ).fetchone()
                else:
                    return False
                if not row:
                    return False
                period_end = _parse_iso_dt(row[0])
                eff_status = (
                    "cancel_at_period_end"
                    if clean_status == "cancelled" and period_end and period_end > now
                    else clean_status
                )
                conn.execute(
                    "UPDATE autolysis_subscriptions SET status = %s, updated_at = %s WHERE owner_id = %s",
                    (eff_status, now, row[1]),
                )
                return True
        with _MEM_LOCK:
            target = None
            if owner_id and owner_id in _MEM_STATE["subscriptions"]:
                target = _MEM_STATE["subscriptions"][owner_id]
            elif provider_sub_id:
                target = next(
                    (s for s in _MEM_STATE["subscriptions"].values() if s.get("provider_sub_id") == provider_sub_id),
                    None,
                )
            if not target:
                return False
            period_end = _parse_iso_dt(target.get("current_period_end"))
            target["status"] = (
                "cancel_at_period_end"
                if clean_status == "cancelled" and period_end and period_end > now
                else clean_status
            )
            target["updated_at"] = now.isoformat()
            return True

    def grant_credits(
        self,
        owner_id: str,
        credits: int,
        reason: str = "manual_grant",
        payment_ref: str | None = None,
    ) -> dict:
        amt = int(credits)
        if amt <= 0:
            raise ValueError("credits grant must be positive.")
        entry = {
            "id": f"crd_{uuid.uuid4().hex[:16]}",
            "owner_id": owner_id,
            "delta": amt,
            "reason": _strip_ctrl(reason, 60) or "credit_grant",
            "job_id": None,
            "payment_ref": _strip_ctrl(payment_ref, 80) if payment_ref else None,
            "created_at": _now_utc().isoformat(),
        }
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO autolysis_report_credits_ledger
                        (id, owner_id, delta, reason, job_id, payment_ref, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        entry["id"], owner_id, amt, entry["reason"],
                        None, entry["payment_ref"], _now_utc(),
                    ),
                )
        else:
            with _MEM_LOCK:
                _MEM_STATE["credits_ledger"].append(entry)
        return entry

    def reserve_job_credit(self, owner_id: str, job_id: str) -> dict:
        """Atomically reserve 1 report credit for `job_id`. Never double-spends the last credit."""
        now = _now_utc()
        entry_id = f"crd_{uuid.uuid4().hex[:16]}"
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                # Per-owner advisory lock serializes concurrent submits in Postgres.
                conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"credits:{owner_id}",))
                existing = conn.execute(
                    """
                    SELECT 1 FROM autolysis_report_credits_ledger
                    WHERE owner_id = %s AND job_id = %s AND reason = 'job_reserved'
                    LIMIT 1
                    """,
                    (owner_id, job_id),
                ).fetchone()
                brow = conn.execute(
                    "SELECT COALESCE(SUM(delta), 0) FROM autolysis_report_credits_ledger WHERE owner_id = %s",
                    (owner_id,),
                ).fetchone()
                bal = max(0, int(brow[0] if brow else 0))
                if existing:
                    return {"reserved": True, "mode": "credit", "balance_after": bal, "duplicate": True}
                if bal < 1:
                    return {"reserved": False, "mode": "insufficient", "balance_after": bal}
                conn.execute(
                    """
                    INSERT INTO autolysis_report_credits_ledger
                        (id, owner_id, delta, reason, job_id, payment_ref, created_at)
                    VALUES (%s, %s, -1, 'job_reserved', %s, NULL, %s)
                    """,
                    (entry_id, owner_id, job_id, now),
                )
                return {"reserved": True, "mode": "credit", "balance_after": bal - 1}

        with _MEM_LOCK:
            existing = any(
                e["owner_id"] == owner_id and e.get("job_id") == job_id and e["reason"] == "job_reserved"
                for e in _MEM_STATE["credits_ledger"]
            )
            bal = max(0, sum(int(e["delta"]) for e in _MEM_STATE["credits_ledger"] if e["owner_id"] == owner_id))
            if existing:
                return {"reserved": True, "mode": "credit", "balance_after": bal, "duplicate": True}
            if bal < 1:
                return {"reserved": False, "mode": "insufficient", "balance_after": bal}
            _MEM_STATE["credits_ledger"].append({
                "id": entry_id,
                "owner_id": owner_id,
                "delta": -1,
                "reason": "job_reserved",
                "job_id": job_id,
                "payment_ref": None,
                "created_at": now.isoformat(),
            })
            return {"reserved": True, "mode": "credit", "balance_after": bal - 1}

    def commit_job_credit(self, owner_id: str, job_id: str) -> bool:
        """Append terminal `job_completed` marker (delta 0) so committed jobs cannot be refunded."""
        now = _now_utc()
        entry_id = f"crd_{uuid.uuid4().hex[:16]}"
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"credits:{owner_id}",))
                rows = conn.execute(
                    "SELECT reason FROM autolysis_report_credits_ledger WHERE owner_id = %s AND job_id = %s",
                    (owner_id, job_id),
                ).fetchall()
                reasons = {r[0] for r in rows}
                if "job_reserved" not in reasons or "job_completed" in reasons or any(r.startswith("refund_") for r in reasons):
                    return False
                conn.execute(
                    """
                    INSERT INTO autolysis_report_credits_ledger
                        (id, owner_id, delta, reason, job_id, payment_ref, created_at)
                    VALUES (%s, %s, 0, 'job_completed', %s, NULL, %s)
                    """,
                    (entry_id, owner_id, job_id, now),
                )
                return True

        with _MEM_LOCK:
            reasons = {
                e["reason"]
                for e in _MEM_STATE["credits_ledger"]
                if e["owner_id"] == owner_id and e.get("job_id") == job_id
            }
            if "job_reserved" not in reasons or "job_completed" in reasons or any(r.startswith("refund_") for r in reasons):
                return False
            _MEM_STATE["credits_ledger"].append({
                "id": entry_id,
                "owner_id": owner_id,
                "delta": 0,
                "reason": "job_completed",
                "job_id": job_id,
                "payment_ref": None,
                "created_at": now.isoformat(),
            })
            return True

    def refund_job_credit(self, owner_id: str, job_id: str, reason: str = "refund_job_error") -> bool:
        """Atomically refund a reserved credit on error/cancel/timeout (zero_error_penalty: true)."""
        clean_reason = _strip_ctrl(reason, 60) or "refund_job_error"
        if not clean_reason.startswith("refund_"):
            clean_reason = f"refund_{clean_reason}"[:60]
        now = _now_utc()
        entry_id = f"crd_{uuid.uuid4().hex[:16]}"
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"credits:{owner_id}",))
                rows = conn.execute(
                    "SELECT reason FROM autolysis_report_credits_ledger WHERE owner_id = %s AND job_id = %s",
                    (owner_id, job_id),
                ).fetchall()
                reasons = {r[0] for r in rows}
                if "job_reserved" not in reasons or "job_completed" in reasons or any(r.startswith("refund_") for r in reasons):
                    return False
                conn.execute(
                    """
                    INSERT INTO autolysis_report_credits_ledger
                        (id, owner_id, delta, reason, job_id, payment_ref, created_at)
                    VALUES (%s, %s, 1, %s, %s, NULL, %s)
                    """,
                    (entry_id, owner_id, clean_reason, job_id, now),
                )
                return True

        with _MEM_LOCK:
            reasons = {
                e["reason"]
                for e in _MEM_STATE["credits_ledger"]
                if e["owner_id"] == owner_id and e.get("job_id") == job_id
            }
            if "job_reserved" not in reasons or "job_completed" in reasons or any(r.startswith("refund_") for r in reasons):
                return False
            _MEM_STATE["credits_ledger"].append({
                "id": entry_id,
                "owner_id": owner_id,
                "delta": 1,
                "reason": clean_reason,
                "job_id": job_id,
                "payment_ref": None,
                "created_at": now.isoformat(),
            })
            return True

    def reserve_job_entitlement(self, owner_id: str, job_id: str) -> dict:
        """Atomically enforce monthly quota or reserve a Report Pack credit."""
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"quota:{owner_id}",))
                return self._reserve_job_entitlement_locked(owner_id, job_id)
        with _MEM_LOCK:
            return self._reserve_job_entitlement_locked(owner_id, job_id)

    def _reserve_job_entitlement_locked(self, owner_id: str, job_id: str) -> dict:
        ent = self.get_entitlement(owner_id)
        tier = ent["plan_tier"]
        summary = usage_repo.get_usage_summary(owner_id, plan_tier=tier)
        used = int(summary["usage"].get("jobs_count", 0))
        monthly_limit = PLAN_LIMITS.get(tier, PLAN_LIMITS["free"]).get("monthly_jobs")

        if ent.get("has_active_subscription"):
            if monthly_limit is None or used < int(monthly_limit):
                return {"allowed": True, "reserved": False, "mode": "subscription", "plan_tier": tier}
            # Allow overflow onto purchased Report Pack credits if available.
            if ent["report_credits_balance"] > 0:
                res = self.reserve_job_credit(owner_id, job_id)
                if res["reserved"]:
                    return {"allowed": True, "reserved": True, "mode": "credit", "plan_tier": tier}
            return {
                "allowed": False,
                "reserved": False,
                "mode": "monthly_quota_exceeded",
                "plan_tier": tier,
                "error": f"Monthly quota ({monthly_limit} analyses) reached for your {tier} plan.",
            }

        if ent["report_credits_balance"] > 0:
            res = self.reserve_job_credit(owner_id, job_id)
            if res["reserved"]:
                return {"allowed": True, "reserved": True, "mode": "credit", "plan_tier": "report_pack"}

        free_limit = int(PLAN_LIMITS["free"]["monthly_jobs"])
        if used < free_limit:
            return {"allowed": True, "reserved": False, "mode": "free_quota", "plan_tier": "free"}
        return {
            "allowed": False,
            "reserved": False,
            "mode": "quota_exceeded",
            "plan_tier": "free",
            "error": f"Free tier monthly quota ({free_limit} analyses) reached. Upgrade or add a Report Pack Pass.",
        }

    def record_payment_event_and_grant(
        self,
        provider: str,
        event_id: str,
        owner_id: str,
        sku: str,
        payload_hash: str,
        payment_ref: str | None = None,
        provider_customer_id: str | None = None,
        provider_sub_id: str | None = None,
    ) -> dict:
        """Atomically guard against webhook replay & paired-event double grants."""
        from services.billing.base import BILLING_SKUS

        tier_rank = {"free": 0, "report_pack": 1, "pro": 2, "team": 3, "enterprise": 4}
        clean_provider = _strip_ctrl(provider, 32).lower()
        clean_event_id = _strip_ctrl(event_id, 128)
        clean_owner = _strip_ctrl(owner_id, 128)
        clean_ref = _strip_ctrl(payment_ref, 128) if payment_ref else ""
        item = BILLING_SKUS.get(sku)
        if not clean_provider or not clean_event_id or not clean_owner:
            raise ValueError("provider, event_id, and owner_id are required.")
        if not item:
            raise ValueError(f"Unknown billing SKU: {sku}")

        now = _now_utc()
        kind = item["kind"]
        credits_to_add = int(item.get("credits", 0)) if kind == "credits" else 0
        duration_days = (365 if item.get("interval") == "annual" else 30) if kind == "subscription" else 0
        ref_dedupe_key = f"ref:{clean_ref}" if clean_ref else None

        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO autolysis_payment_events (provider, event_id, status, payload_hash, created_at)
                    VALUES (%s, %s, 'processed', %s, %s)
                    ON CONFLICT (provider, event_id) DO NOTHING
                    """,
                    (clean_provider, clean_event_id, _strip_ctrl(payload_hash, 128), now),
                )
                if cur.rowcount == 0:
                    return {"status": "duplicate", "granted": False}
                if ref_dedupe_key:
                    ref_cur = conn.execute(
                        """
                        INSERT INTO autolysis_payment_events (provider, event_id, status, payload_hash, created_at)
                        VALUES (%s, %s, 'processed', %s, %s)
                        ON CONFLICT (provider, event_id) DO NOTHING
                        """,
                        (clean_provider, ref_dedupe_key, _strip_ctrl(payload_hash, 128), now),
                    )
                    if ref_cur.rowcount == 0:
                        return {"status": "duplicate", "granted": False}
                if kind == "credits":
                    conn.execute(
                        """
                        INSERT INTO autolysis_report_credits_ledger
                            (id, owner_id, delta, reason, job_id, payment_ref, created_at)
                        VALUES (%s, %s, %s, 'purchase_report_pack', NULL, %s, %s)
                        """,
                        (f"crd_{uuid.uuid4().hex[:16]}", clean_owner, credits_to_add, clean_ref or clean_event_id, now),
                    )
                else:
                    existing_sub = conn.execute(
                        "SELECT plan_tier, current_period_end, status FROM autolysis_subscriptions WHERE owner_id = %s FOR UPDATE",
                        (clean_owner,),
                    ).fetchone()
                    target_tier = item["plan_tier"]
                    base_dt = now
                    if existing_sub and existing_sub[2] in {"active", "cancel_at_period_end"}:
                        prev_end = _parse_iso_dt(existing_sub[1])
                        if prev_end and prev_end > now:
                            # Refuse silent downgrade of a higher active tier.
                            if tier_rank.get(target_tier, 0) < tier_rank.get(existing_sub[0], 0):
                                return {"status": "ignored_downgrade", "granted": False, "plan_tier": existing_sub[0]}
                            base_dt = prev_end
                    period_end = base_dt + timedelta(days=duration_days)
                    conn.execute(
                        """
                        INSERT INTO autolysis_subscriptions
                            (owner_id, plan_tier, provider, provider_customer_id, provider_sub_id, status, current_period_end, updated_at)
                        VALUES (%s, %s, %s, %s, %s, 'active', %s, %s)
                        ON CONFLICT (owner_id) DO UPDATE SET
                            plan_tier = EXCLUDED.plan_tier,
                            provider = EXCLUDED.provider,
                            provider_customer_id = COALESCE(EXCLUDED.provider_customer_id, autolysis_subscriptions.provider_customer_id),
                            provider_sub_id = COALESCE(EXCLUDED.provider_sub_id, autolysis_subscriptions.provider_sub_id),
                            status = 'active',
                            current_period_end = EXCLUDED.current_period_end,
                            updated_at = EXCLUDED.updated_at
                        """,
                        (clean_owner, target_tier, clean_provider, provider_customer_id, provider_sub_id, period_end, now),
                    )
        else:
            with _MEM_LOCK:
                key = (clean_provider, clean_event_id)
                ref_key = (clean_provider, ref_dedupe_key) if ref_dedupe_key else None
                if key in _MEM_STATE["payment_events"] or (ref_key and ref_key in _MEM_STATE["payment_events"]):
                    return {"status": "duplicate", "granted": False}
                _MEM_STATE["payment_events"].add(key)
                if ref_key:
                    _MEM_STATE["payment_events"].add(ref_key)
                if kind == "credits":
                    _MEM_STATE["credits_ledger"].append({
                        "id": f"crd_{uuid.uuid4().hex[:16]}",
                        "owner_id": clean_owner,
                        "delta": credits_to_add,
                        "reason": "purchase_report_pack",
                        "job_id": None,
                        "payment_ref": clean_ref or clean_event_id,
                        "created_at": now.isoformat(),
                    })
                else:
                    existing_sub = _MEM_STATE["subscriptions"].get(clean_owner)
                    target_tier = item["plan_tier"]
                    base_dt = now
                    if existing_sub and existing_sub.get("status") in {"active", "cancel_at_period_end"}:
                        prev_end = _parse_iso_dt(existing_sub.get("current_period_end"))
                        if prev_end and prev_end > now:
                            if tier_rank.get(target_tier, 0) < tier_rank.get(existing_sub.get("plan_tier"), 0):
                                return {"status": "ignored_downgrade", "granted": False, "plan_tier": existing_sub.get("plan_tier")}
                            base_dt = prev_end
                    period_end = base_dt + timedelta(days=duration_days)
                    _MEM_STATE["subscriptions"][clean_owner] = {
                        "owner_id": clean_owner,
                        "plan_tier": target_tier,
                        "provider": clean_provider,
                        "provider_customer_id": provider_customer_id or (existing_sub or {}).get("provider_customer_id"),
                        "provider_sub_id": provider_sub_id or (existing_sub or {}).get("provider_sub_id"),
                        "status": "active",
                        "current_period_end": period_end.isoformat(),
                        "updated_at": now.isoformat(),
                    }

        audit_repo.log_event(
            clean_owner,
            "billing.payment_processed",
            "billing",
            clean_event_id,
            metadata={"provider": clean_provider, "sku": sku, "credits_added": credits_to_add},
        )
        return {
            "status": "processed",
            "granted": True,
            "sku": sku,
            "plan_tier": item["plan_tier"],
            "credits_added": credits_to_add,
        }


billing_repo = BillingRepository()
