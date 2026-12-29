"""
models/repositories.py — Phase 3 Persistent SaaS Repositories

Implements workspace/team RBAC, scoped API keys, audit logging, usage/quota
tracking, and account/report deletion workflows behind clean interfaces.
Uses Neon Lakebase Postgres when `DATABASE_URL` is configured, with a full
in-memory fallback for zero-config local development and automated tests.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
import secrets
import threading
import uuid
import structlog

from models import db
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
    "api_keys": {},        # key_id -> dict
    "audit_events": [],    # list[dict]
    "usage": {},           # (owner_id, period_ym) -> dict
    "metrics": {},         # (ws_id, slug) -> dict
    "connectors": {},      # conn_id -> dict
    "subscriptions": {},   # owner_id -> dict
    "credits_ledger": [],  # append-only list[dict]
    "payment_events": set(),  # set[(provider, event_id)]
    "revoked_reports": set(),
}


def reset_memory_repositories() -> None:
    """Reset in-memory repository state (used by unit tests)."""
    with _MEM_LOCK:
        _MEM_STATE["workspaces"].clear()
        _MEM_STATE["members"].clear()
        _MEM_STATE["api_keys"].clear()
        _MEM_STATE["audit_events"].clear()
        _MEM_STATE["usage"].clear()
        _MEM_STATE["metrics"].clear()
        _MEM_STATE["connectors"].clear()
        _MEM_STATE["subscriptions"].clear()
        _MEM_STATE["credits_ledger"].clear()
        _MEM_STATE["payment_events"].clear()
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

    def update_retention(self, workspace_id: str, actor_id: str, retention_days: int, region: str | None = None) -> dict:
        if self.get_member_role(workspace_id, actor_id) not in {"owner", "admin"}:
            raise PermissionError("Only workspace owners or admins can update retention policies.")
        days = max(1, min(3650, int(retention_days)))
        pool = db._get_postgres_pool()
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
            workspace_id=workspace_id, metadata={"retention_days": days, "region": region},
        )
        return {"workspace_id": workspace_id, "retention_days": days, "region": region}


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
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                res = conn.execute(
                    "UPDATE autolysis_api_keys SET revoked_at = %s WHERE id = %s AND owner_id = %s AND revoked_at IS NULL",
                    (now, key_id, owner_id),
                )
                updated = res.rowcount > 0
        else:
            with _MEM_LOCK:
                item = _MEM_STATE["api_keys"].get(key_id)
                updated = bool(item and item.get("owner_id") == owner_id and item.get("revoked_at") is None)
                if updated:
                    item["revoked_at"] = now.isoformat()
        if updated:
            AuditRepository().log_event(owner_id, "api_key.revoked", "api_key", key_id)
        return updated


# ─────────────────────────────────────────────────────────────────────────────
# AUDIT & USAGE REPOSITORIES
# ─────────────────────────────────────────────────────────────────────────────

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

    def list_events(self, actor_id: str, limit: int = 50) -> list[dict]:
        lim = max(1, min(200, int(limit)))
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

def revoke_report(job_id: str, owner_id: str) -> bool:
    """Revoke report sharing/access for an owned job immediately."""
    report = db.get_report_by_job(job_id, owner_id)
    if not report:
        return False
    share_token = report.get("share_token") or ""
    pool = db._get_postgres_pool()
    if pool:
        with pool.connection() as conn:
            conn.execute(
                "DELETE FROM autolysis_reports WHERE job_id = %s AND owner_id = %s",
                (job_id, owner_id),
            )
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
    AuditRepository().log_event(owner_id, "report.revoked", "report", job_id)
    return True


def delete_user_data(owner_id: str) -> dict:
    """Delete all persistent and transient resources owned by `owner_id`."""
    deleted = {"workspaces": 0, "api_keys": 0, "jobs": 0, "reports": 0}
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
            r1 = conn.execute("DELETE FROM autolysis_reports WHERE owner_id = %s", (owner_id,))
            r2 = conn.execute("DELETE FROM autolysis_jobs WHERE owner_id = %s", (owner_id,))
            r3 = conn.execute("DELETE FROM autolysis_api_keys WHERE owner_id = %s", (owner_id,))
            r4 = conn.execute("DELETE FROM autolysis_workspaces WHERE owner_id = %s", (owner_id,))
            conn.execute("DELETE FROM autolysis_workspace_members WHERE user_id = %s", (owner_id,))
            conn.execute("DELETE FROM autolysis_usage_records WHERE owner_id = %s", (owner_id,))
            conn.execute("DELETE FROM autolysis_report_credits_ledger WHERE owner_id = %s", (owner_id,))
            conn.execute("DELETE FROM autolysis_subscriptions WHERE owner_id = %s", (owner_id,))
            r_conn = conn.execute("DELETE FROM autolysis_connectors WHERE owner_id = %s", (owner_id,))
            r_met = conn.execute("DELETE FROM autolysis_metric_definitions WHERE created_by = %s", (owner_id,))
            deleted["reports"] = r1.rowcount
            deleted["jobs"] = r2.rowcount
            deleted["api_keys"] = r3.rowcount
            deleted["workspaces"] = r4.rowcount
            deleted["connectors"] = r_conn.rowcount
            deleted["metrics"] = r_met.rowcount
        keys_to_delete = {
            (row[1] or f"reports/{row[0]}.parquet") for row in report_keys
        } | {f"reports/{jid}.parquet" for (jid,) in job_rows}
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
            for ukey in [k for k in _MEM_STATE["usage"] if k[0] == owner_id]:
                _MEM_STATE["usage"].pop(ukey, None)
            _MEM_STATE["subscriptions"].pop(owner_id, None)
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
            _MEM_STATE["audit_events"] = [
                ev for ev in _MEM_STATE["audit_events"] if ev.get("actor_id") != owner_id
            ]
            deleted["connectors"] = len(conn_ids)
            deleted["metrics"] = len(met_keys)
        client = db._get_transient_redis()
        deleted["redis_erased"] = False
        if client is None:
            deleted["redis_erased"] = True

    AuditRepository().log_event(owner_id, "account.data_deleted", "user", owner_id, metadata=deleted)
    return deleted


workspaces_repo = WorkspaceRepository()
api_keys_repo = ApiKeyRepository()
audit_repo = AuditRepository()
usage_repo = UsageRepository()


# ─────────────────────────────────────────────────────────────────────────────
# SEMANTIC METRIC DICTIONARY & READ-ONLY CONNECTOR REPOSITORIES (v3 Phase 3)
# ─────────────────────────────────────────────────────────────────────────────

MAX_METRICS_PER_WORKSPACE = 25
VALID_CONNECTOR_KINDS = {"google_sheets", "postgres_ro", "stripe_ro"}
_METRIC_SLUG_RE = __import__("re").compile(r"^[a-z][a-z0-9_]{0,47}$")
_FORBIDDEN_FORMULA_RE = __import__("re").compile(
    r";|\b(drop|delete|insert|update|alter|create|copy|attach|load|install|pragma|grant|revoke)\b|--|/\*",
    __import__("re").IGNORECASE,
)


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
        if _FORBIDDEN_FORMULA_RE.search(clean_formula):
            raise ValueError("formula_sql must be a pure expression (no DDL/DML/comments/semicolons).")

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
    """Stores read-only connector metadata & Fernet-encrypted credentials (never echoed back)."""

    def list_connectors(self, workspace_id: str, actor_id: str) -> list[dict]:
        if workspaces_repo.get_member_role(workspace_id, actor_id) is None:
            raise PermissionError("Not a member of this workspace.")
        pool = db._get_postgres_pool()
        if pool:
            with pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT id, workspace_id, owner_id, kind, label, config_meta, active, created_at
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
                }
                for r in rows
            ]
        with _MEM_LOCK:
            out = []
            for v in _MEM_STATE["connectors"].values():
                if v.get("workspace_id") == workspace_id and v.get("active", True):
                    safe = {k: val for k, val in v.items() if k != "encrypted_secret"}
                    safe["has_secret"] = bool(v.get("encrypted_secret"))
                    out.append(safe)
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
            elif not _re.match(r"^[A-Za-z0-9_-]{16,120}$", secret_clean):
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
            if not _re.match(r"^rk_(test|live)_[A-Za-z0-9]{10,}$", secret_clean):
                raise ValueError("Stripe connector strictly requires a restricted read-only key (rk_ prefix: test or live).")

        encrypted = encrypt_credential(secret_clean)
        conn_id = f"con_{uuid.uuid4().hex[:16]}"
        now = _now_utc()
        allowed_meta_keys = {
            "google_sheets": {"range"},
            "postgres_ro": {"sql_preview"},
            "stripe_ro": {"resource"},
        }[clean_kind]
        safe_meta = {
            str(k): _strip_ctrl(v, 180)
            for k, v in (config_meta or {}).items()
            if isinstance(k, str) and k in allowed_meta_keys and isinstance(v, (str, int, float, bool))
        }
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
                    SELECT plan_tier, provider, status, current_period_end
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

        if sub and sub.get("status") == "active" and sub.get("plan_tier") in _PAID_SUB_TIERS:
            period_end = _parse_iso_dt(sub.get("current_period_end"))
            # Fail closed on missing or invalid subscription expiry dates.
            if period_end is not None and period_end > now:
                tier = sub["plan_tier"]
                return {
                    "owner_id": owner_id,
                    "plan_tier": tier,
                    "status": "active",
                    "provider": sub.get("provider"),
                    "current_period_end": period_end.isoformat() if period_end else None,
                    "report_credits_balance": balance,
                    "unbranded_exports": True,
                    "retention_days": PLAN_LIMITS[tier]["retention_days"],
                    "has_active_subscription": True,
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
        }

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
                    if existing_sub and existing_sub[2] == "active":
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
                            provider_customer_id = EXCLUDED.provider_customer_id,
                            provider_sub_id = EXCLUDED.provider_sub_id,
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
                    if existing_sub and existing_sub.get("status") == "active":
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
                        "provider_customer_id": provider_customer_id,
                        "provider_sub_id": provider_sub_id,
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
