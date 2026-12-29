"""Transient job and report state.

Phase 1 deliberately does not persist datasets, reports, or PDFs. State is
kept in Neon Postgres with a short TTL when ``DATABASE_URL`` is configured,
then Redis, then an in-memory store for local development. Firebase is used
only by services/auth.py for token verification.
"""

import json
import os
import secrets
import string
from datetime import datetime, timedelta, timezone

import structlog

logger = structlog.get_logger()

TRANSIENT_TTL_SECONDS = int(os.getenv("TRANSIENT_TTL_SECONDS", "7200"))
_mock_store: dict = {"jobs": {}, "reports": {}, "tokens": {}}
_transient_redis = None
_postgres_pool = None


def _get_db():
    """Compatibility hook used by Firebase Admin authentication setup.

    It initializes Firebase Admin when service-account credentials are present,
    but does not create or read Firestore documents.
    """
    try:
        import firebase_admin
        from firebase_admin import credentials, firestore

        if not firebase_admin._apps:
            creds_path = os.getenv("FIREBASE_CREDENTIALS_PATH", "firebase-credentials.json")
            if not os.path.isabs(creds_path):
                creds_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), creds_path
                )
            b64 = os.getenv("FIREBASE_CREDENTIALS_BASE64")
            if b64:
                import base64
                creds_path = "/tmp/firebase-credentials.json"
                with open(creds_path, "wb") as handle:
                    handle.write(base64.b64decode(b64))
            if not os.path.exists(creds_path):
                return None
            firebase_admin.initialize_app(credentials.Certificate(creds_path))
        return firestore.client()
    except Exception as exc:
        logger.warning("firebase_admin_init_failed", error=str(exc)[:160])
        return None


def _get_transient_redis():
    """Lazy-init Redis over the private/TCP URL for short-lived state."""
    global _transient_redis
    if _transient_redis is not None:
        return _transient_redis
    url = os.getenv("UPSTASH_REDIS_TCP_URL", "")
    if not url.startswith(("redis://", "rediss://")):
        return None
    try:
        from redis import Redis
        client = Redis.from_url(url, decode_responses=True, socket_timeout=2)
        client.ping()
        _transient_redis = client
        logger.info("transient_redis_connected")
        return _transient_redis
    except Exception as exc:
        logger.warning("transient_redis_unavailable", error=str(exc)[:160])
        return None


def _get_postgres_pool():
    """Return the Neon pooled application connection pool when configured."""
    global _postgres_pool
    if _postgres_pool is not None:
        return _postgres_pool

    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        return None
    try:
        from psycopg_pool import ConnectionPool

        _postgres_pool = ConnectionPool(
            conninfo=database_url,
            min_size=1,
            max_size=int(os.getenv("DATABASE_POOL_MAX_SIZE", "5")),
            timeout=5,
            max_idle=60,
            max_lifetime=300,
            check=ConnectionPool.check_connection,
            kwargs={
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 3,
            },
            open=True,
        )
        _ensure_postgres_schema(_postgres_pool)
        logger.info("neon_postgres_connected")
        return _postgres_pool
    except Exception as exc:
        if _postgres_pool is not None:
            try:
                _postgres_pool.close()
            except Exception:
                pass
        logger.warning("neon_postgres_unavailable", error=str(exc)[:160])
        _postgres_pool = None
        return None


def _ensure_postgres_schema(pool):
    """Create the small transient schema; no uploaded files are stored."""
    statements = (
        """
        CREATE TABLE IF NOT EXISTS autolysis_jobs (
            id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            status TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_format TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            completed_at TIMESTAMPTZ,
            error_msg TEXT,
            progress INTEGER NOT NULL DEFAULT 0,
            progress_label TEXT NOT NULL DEFAULT 'Queued',
            expires_at TIMESTAMPTZ NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS autolysis_reports (
            job_id TEXT PRIMARY KEY REFERENCES autolysis_jobs(id) ON DELETE CASCADE,
            owner_id TEXT NOT NULL,
            share_token TEXT UNIQUE,
            filename TEXT NOT NULL,
            readme TEXT NOT NULL DEFAULT '',
            charts_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            summary_context JSONB NOT NULL DEFAULT '{}'::jsonb,
            column_info JSONB NOT NULL DEFAULT '{}'::jsonb,
            anomaly_data JSONB NOT NULL DEFAULT '{}'::jsonb,
            parquet_object_key TEXT,
            parquet_bytes INTEGER,
            created_at TIMESTAMPTZ NOT NULL,
            expires_at TIMESTAMPTZ NOT NULL
        )
        """,
        "ALTER TABLE autolysis_reports ADD COLUMN IF NOT EXISTS parquet_object_key TEXT",
        "ALTER TABLE autolysis_reports ADD COLUMN IF NOT EXISTS parquet_bytes INTEGER",
        "ALTER TABLE autolysis_jobs ADD COLUMN IF NOT EXISTS workspace_id TEXT",
        "ALTER TABLE autolysis_jobs ADD COLUMN IF NOT EXISTS created_by TEXT",
        "ALTER TABLE autolysis_reports ADD COLUMN IF NOT EXISTS workspace_id TEXT",
        "ALTER TABLE autolysis_reports ADD COLUMN IF NOT EXISTS created_by TEXT",
        "CREATE INDEX IF NOT EXISTS autolysis_jobs_expiry_idx ON autolysis_jobs (expires_at)",
        "CREATE INDEX IF NOT EXISTS autolysis_jobs_ws_idx ON autolysis_jobs (workspace_id) WHERE workspace_id IS NOT NULL",
        "CREATE INDEX IF NOT EXISTS autolysis_reports_expiry_idx ON autolysis_reports (expires_at)",
        "CREATE INDEX IF NOT EXISTS autolysis_reports_ws_created_idx ON autolysis_reports (workspace_id, created_at DESC, job_id DESC) WHERE workspace_id IS NOT NULL",
        "CREATE INDEX IF NOT EXISTS autolysis_reports_share_token_idx ON autolysis_reports (share_token)",
    )
    # Use the direct URL for DDL when Neon supplied one. Runtime traffic keeps
    # using the pooled URL, as recommended for a web application.
    if os.getenv("DATABASE_URL_UNPOOLED"):
        from psycopg import connect
        connection_context = connect(os.environ["DATABASE_URL_UNPOOLED"], connect_timeout=5)
    else:
        connection_context = pool.connection()
    with connection_context as connection:
        for statement in statements:
            connection.execute(statement)


def _postgres_cleanup(connection):
    # Transaction-scoped advisory lock (safe on Neon PgBouncer transaction pooling).
    got_lock = connection.execute("SELECT pg_try_advisory_xact_lock(hashtext('autolysis:lazy_purge'))").fetchone()
    if not got_lock or not got_lock[0]:
        return
    connection.execute(
        "DELETE FROM autolysis_reports WHERE ctid IN "
        "(SELECT ctid FROM autolysis_reports WHERE expires_at <= NOW() LIMIT 50)"
    )
    connection.execute(
        "DELETE FROM autolysis_jobs WHERE ctid IN "
        "(SELECT ctid FROM autolysis_jobs WHERE expires_at <= NOW() LIMIT 50)"
    )


def _postgres_job(row) -> dict:
    return {
        "id": row[0], "owner_id": row[1], "status": row[2], "filename": row[3],
        "file_format": row[4], "created_at": row[5].isoformat(),
        "completed_at": row[6].isoformat() if row[6] else None, "error_msg": row[7],
        "progress": row[8], "progress_label": row[9],
        "workspace_id": row[10] if len(row) > 10 else None,
        "created_by": row[11] if len(row) > 11 else row[1],
        "expires_at": row[12].isoformat() if len(row) > 12 and row[12] else None,
    }


def _postgres_report(row) -> dict:
    return {
        "id": row[0], "owner_id": row[1], "share_token": row[2] or "",
        "filename": row[3], "readme": row[4], "charts_json": json.dumps(row[5]),
        "summary_context": json.dumps(row[6]), "column_info": json.dumps(row[7]),
        "anomaly_data": json.dumps(row[8]), "created_at": row[9].isoformat(),
        "parquet_object_key": row[10] if len(row) > 10 else None,
        "parquet_bytes": row[11] if len(row) > 11 else None,
        "workspace_id": row[12] if len(row) > 12 else None,
        "created_by": row[13] if len(row) > 13 else row[1],
        "expires_at": row[14].isoformat() if len(row) > 14 and row[14] else None,
    }


def _key(kind: str, identifier: str) -> str:
    return f"autolysis:phase1:{kind}:{identifier}"


def _write(kind: str, identifier: str, value: dict, ttl_seconds: int | None = None):
    ttl = int(ttl_seconds) if ttl_seconds and ttl_seconds > 0 else TRANSIENT_TTL_SECONDS
    client = _get_transient_redis()
    if client:
        client.setex(_key(kind, identifier), ttl, json.dumps(value, default=str))
    else:
        _mock_store.setdefault(kind, {})[identifier] = value


def _read(kind: str, identifier: str) -> dict | None:
    client = _get_transient_redis()
    if client:
        raw = client.get(_key(kind, identifier))
        return json.loads(raw) if raw else None
    value = _mock_store.get(kind, {}).get(identifier)
    if value:
        exp_iso = value.get("expires_at")
        if exp_iso:
            try:
                if datetime.now(timezone.utc) >= datetime.fromisoformat(exp_iso):
                    _mock_store[kind].pop(identifier, None)
                    return None
            except (TypeError, ValueError):
                pass
        else:
            created = value.get("created_at", "")
            try:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(created)).total_seconds()
                if age > TRANSIENT_TTL_SECONDS:
                    _mock_store[kind].pop(identifier, None)
                    return None
            except (TypeError, ValueError):
                pass
    return value


def _owner_matches(value: dict | None, owner_id: str | None) -> bool:
    return bool(value and (owner_id is None or value.get("owner_id") == owner_id))


def create_job(
    job_id: str,
    filename: str,
    file_format: str,
    owner_id: str = "local-dev",
    workspace_id: str | None = None,
    created_by: str | None = None,
    expires_at: datetime | None = None,
) -> dict:
    now = datetime.now(timezone.utc)
    exp = expires_at if expires_at is not None else (now + timedelta(seconds=TRANSIENT_TTL_SECONDS))
    creator = created_by or owner_id
    job = {
        "id": job_id,
        "owner_id": owner_id,
        "workspace_id": workspace_id,
        "created_by": creator,
        "status": "pending",
        "filename": filename,
        "file_format": file_format,
        "created_at": now.isoformat(),
        "expires_at": exp.isoformat(),
        "completed_at": None,
        "error_msg": None,
        "progress": 0,
        "progress_label": "Queued",
    }
    pool = _get_postgres_pool()
    if pool:
        with pool.connection() as connection:
            _postgres_cleanup(connection)
            connection.execute(
                """
                INSERT INTO autolysis_jobs
                    (id, owner_id, workspace_id, created_by, status, filename, file_format, created_at, expires_at)
                VALUES (%s, %s, %s, %s, 'pending', %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET owner_id = EXCLUDED.owner_id,
                    workspace_id = EXCLUDED.workspace_id, created_by = EXCLUDED.created_by,
                    filename = EXCLUDED.filename, file_format = EXCLUDED.file_format,
                    created_at = EXCLUDED.created_at, expires_at = EXCLUDED.expires_at
                """,
                (job_id, owner_id, workspace_id, creator, filename, file_format, now, exp),
            )
        return job
    ttl_s = max(60, int((exp - now).total_seconds()))
    _write("jobs", job_id, job, ttl_seconds=ttl_s)
    return job


def update_job_status(job_id: str, status: str, progress: int = None,
                      progress_label: str = None, error_msg: str = None) -> bool:
    pool = _get_postgres_pool()
    if pool:
        updates = ["status = %s"]
        params = [status]
        if progress is not None:
            updates.append("progress = %s")
            params.append(progress)
        if progress_label is not None:
            updates.append("progress_label = %s")
            params.append(progress_label)
        if error_msg is not None:
            updates.append("error_msg = %s")
            params.append(error_msg)
        if status in ("done", "error", "cancelled"):
            updates.append("completed_at = %s")
            params.append(datetime.now(timezone.utc))
        params.append(job_id)
        terminal_guard = (
            " AND status IN ('pending', 'running')"
            if status == "cancelled"
            else " AND status != 'cancelled'"
        )
        with pool.connection() as connection:
            cur = connection.execute(
                f"UPDATE autolysis_jobs SET {', '.join(updates)} "
                f"WHERE id = %s AND expires_at > NOW(){terminal_guard}",
                params,
            )
            return cur.rowcount == 1
    job = _read("jobs", job_id)
    if not job:
        return False
    cur_status = job.get("status")
    if status == "cancelled" and cur_status in ("done", "error", "cancelled"):
        return False
    if status != "cancelled" and cur_status == "cancelled":
        return False
    job["status"] = status
    if progress is not None:
        job["progress"] = progress
    if progress_label is not None:
        job["progress_label"] = progress_label
    if error_msg is not None:
        job["error_msg"] = error_msg
    if status in ("done", "error", "cancelled"):
        job["completed_at"] = datetime.now(timezone.utc).isoformat()
    _write("jobs", job_id, job)
    return True


def cancel_job(job_id: str, owner_id: str) -> bool | None:
    """Atomically mark a pending/running job as cancelled.

    Returns ``None`` if the job does not exist (or isn't owned by ``owner_id``),
    ``False`` if it is already in a terminal state, and ``True`` if cancelled.
    """
    pool = _get_postgres_pool()
    if pool:
        with pool.connection() as connection:
            cur = connection.execute(
                """
                UPDATE autolysis_jobs
                SET status = 'cancelled',
                    progress_label = 'Cancelled by user.',
                    completed_at = %s
                WHERE id = %s AND owner_id = %s
                  AND expires_at > NOW()
                  AND status IN ('pending', 'running')
                """,
                (datetime.now(timezone.utc), job_id, owner_id),
            )
            if cur.rowcount == 1:
                return True
            exists = connection.execute(
                "SELECT 1 FROM autolysis_jobs WHERE id = %s AND owner_id = %s AND expires_at > NOW()",
                (job_id, owner_id),
            ).fetchone()
            return False if exists else None

    job = get_job(job_id, owner_id)
    if not job:
        return None
    if job.get("status") in ("done", "error", "cancelled"):
        return False   # already terminal
    return update_job_status(job_id, "cancelled", progress_label="Cancelled by user.")


def get_job(job_id: str, owner_id: str | None = None) -> dict | None:
    pool = _get_postgres_pool()
    if pool:
        query = (
            "SELECT id, owner_id, status, filename, file_format, created_at, "
            "completed_at, error_msg, progress, progress_label, workspace_id, created_by, expires_at "
            "FROM autolysis_jobs WHERE id = %s AND expires_at > NOW()"
        )
        params = [job_id]
        if owner_id is not None:
            query += " AND owner_id = %s"
            params.append(owner_id)
        with pool.connection() as connection:
            row = connection.execute(query, params).fetchone()
        return _postgres_job(row) if row else None
    job = _read("jobs", job_id)
    return job if _owner_matches(job, owner_id) else None


def save_report(
    job_id: str,
    report_data: dict,
    owner_id: str = "local-dev",
    workspace_id: str | None = None,
    created_by: str | None = None,
    expires_at: datetime | None = None,
) -> str:
    """Save report with optional opt-in workspace binding and server-capped expiry."""
    share_token = ""
    if os.getenv("REPORT_SHARING_ENABLED", "false").lower() == "true":
        share_token = _generate_share_token()
    now = datetime.now(timezone.utc)
    exp = expires_at if expires_at is not None else (now + timedelta(seconds=TRANSIENT_TTL_SECONDS))
    creator = created_by or owner_id
    report = {
        "id": job_id,
        "owner_id": owner_id,
        "workspace_id": workspace_id,
        "created_by": creator,
        "share_token": share_token,
        "filename": report_data.get("filename", ""),
        "readme": report_data.get("readme", ""),
        "charts_json": json.dumps(report_data.get("charts", [])),
        "summary_context": json.dumps(report_data.get("context", {})),
        "column_info": json.dumps(report_data.get("column_info", {})),
        "anomaly_data": json.dumps(report_data.get("anomaly_data", {})),
        "df_parquet": report_data.get("df_parquet"),   # base64 Parquet for agent mode
        "parquet_object_key": report_data.get("parquet_object_key"),
        "parquet_bytes": report_data.get("parquet_bytes"),
        "created_at": now.isoformat(),
        "expires_at": exp.isoformat(),
    }
    pool = _get_postgres_pool()
    if pool:
        with pool.connection() as connection:
            connection.execute(
                """
                INSERT INTO autolysis_reports
                    (job_id, owner_id, workspace_id, created_by, share_token, filename, readme, charts_json,
                     summary_context, column_info, anomaly_data,
                     parquet_object_key, parquet_bytes, created_at, expires_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb,
                        %s::jsonb, %s, %s, %s, %s)
                ON CONFLICT (job_id) DO UPDATE SET owner_id = EXCLUDED.owner_id,
                    workspace_id = EXCLUDED.workspace_id, created_by = EXCLUDED.created_by,
                    share_token = EXCLUDED.share_token, filename = EXCLUDED.filename,
                    readme = EXCLUDED.readme, charts_json = EXCLUDED.charts_json,
                    summary_context = EXCLUDED.summary_context,
                    column_info = EXCLUDED.column_info, anomaly_data = EXCLUDED.anomaly_data,
                    parquet_object_key = EXCLUDED.parquet_object_key,
                    parquet_bytes = EXCLUDED.parquet_bytes,
                    created_at = EXCLUDED.created_at, expires_at = EXCLUDED.expires_at
                """,
                (
                    job_id, owner_id, workspace_id, creator, share_token or None, report["filename"],
                    report["readme"], report["charts_json"], report["summary_context"],
                    report["column_info"], report["anomaly_data"],
                    report["parquet_object_key"], report["parquet_bytes"], now, exp,
                ),
            )
        return share_token
    ttl_s = max(60, int((exp - now).total_seconds()))
    _write("reports", job_id, report, ttl_seconds=ttl_s)
    if share_token:
        _write("tokens", share_token, {"job_id": job_id}, ttl_seconds=ttl_s)
    return share_token


def get_report_by_job(job_id: str, owner_id: str | None = None) -> dict | None:
    pool = _get_postgres_pool()
    if pool:
        query = (
            "SELECT job_id, owner_id, share_token, filename, readme, charts_json, "
            "summary_context, column_info, anomaly_data, created_at, "
            "parquet_object_key, parquet_bytes, workspace_id, created_by, expires_at "
            "FROM autolysis_reports WHERE job_id = %s AND expires_at > NOW()"
        )
        params = [job_id]
        if owner_id is not None:
            query += " AND owner_id = %s"
            params.append(owner_id)
        with pool.connection() as connection:
            row = connection.execute(query, params).fetchone()
        return _postgres_report(row) if row else None
    report = _read("reports", job_id)
    return report if _owner_matches(report, owner_id) else None


def get_report_by_token(share_token: str) -> dict | None:
    if os.getenv("REPORT_SHARING_ENABLED", "false").lower() != "true":
        return None
    pool = _get_postgres_pool()
    if pool:
        with pool.connection() as connection:
            row = connection.execute(
                """
                SELECT job_id, owner_id, share_token, filename, readme, charts_json,
                       summary_context, column_info, anomaly_data, created_at,
                       parquet_object_key, parquet_bytes, workspace_id, created_by, expires_at
                FROM autolysis_reports
                WHERE share_token = %s AND expires_at > NOW()
                """,
                (share_token,),
            ).fetchone()
        return _postgres_report(row) if row else None
    token = _read("tokens", share_token)
    return get_report_by_job(token.get("job_id")) if token else None


def _report_summary_from_dict(rec: dict, metrics_applied: list[dict] | None = None) -> dict:
    raw_applied = metrics_applied
    if raw_applied is None:
        try:
            ctx = json.loads(rec.get("summary_context") or "{}")
            raw_applied = ctx.get("metrics_applied") if isinstance(ctx, dict) else []
        except Exception:
            raw_applied = []
    safe_applied = [
        {"slug": m.get("slug"), "label": m.get("label"), "unit": m.get("unit")}
        for m in (raw_applied or [])
        if isinstance(m, dict)
    ]
    return {
        "job_id": rec.get("id") or rec.get("job_id"),
        "workspace_id": rec.get("workspace_id"),
        "filename": rec.get("filename", ""),
        "created_by": rec.get("created_by") or rec.get("owner_id"),
        "created_at": rec.get("created_at"),
        "expires_at": rec.get("expires_at"),
        "share_token": rec.get("share_token") or "",
        "share_enabled": bool(rec.get("share_token")),
        "metrics_applied": safe_applied,
        "metrics_count": len(safe_applied),
    }


def count_workspace_reports(workspace_id: str) -> int:
    pool = _get_postgres_pool()
    if pool:
        with pool.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM autolysis_reports WHERE workspace_id = %s AND expires_at > NOW()",
                (workspace_id,),
            ).fetchone()
        return int(row[0] if row else 0)
    now = datetime.now(timezone.utc)
    cnt = 0
    for rec in list(_mock_store.get("reports", {}).values()):
        if rec.get("workspace_id") != workspace_id:
            continue
        exp = rec.get("expires_at")
        if exp:
            try:
                if datetime.fromisoformat(exp) <= now:
                    continue
            except (TypeError, ValueError):
                pass
        cnt += 1
    return cnt


def list_workspace_reports(workspace_id: str, limit: int = 20, cursor: str | None = None) -> tuple[list[dict], str | None]:
    """Keyset-paginated summary-only workspace reports (never returns charts_json or readme)."""
    import base64
    lim = max(1, min(50, int(limit)))
    cur_dt = None
    cur_id = None
    if cursor:
        try:
            decoded = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
            ts_s, jid = decoded.split("|", 1)
            cur_dt = datetime.fromisoformat(ts_s)
            cur_id = jid
        except Exception:
            cur_dt = None
            cur_id = None

    def _encode_cursor(ts_iso: str, jid: str) -> str:
        return base64.urlsafe_b64encode(f"{ts_iso}|{jid}".encode("utf-8")).decode("ascii")

    pool = _get_postgres_pool()
    if pool:
        with pool.connection() as conn:
            _postgres_cleanup(conn)
            if cur_dt is not None and cur_id is not None:
                rows = conn.execute(
                    """
                    SELECT job_id, workspace_id, filename, created_by, owner_id,
                           created_at, expires_at, share_token,
                           COALESCE(summary_context->'metrics_applied', '[]'::jsonb)
                    FROM autolysis_reports
                    WHERE workspace_id = %s AND expires_at > NOW()
                      AND (created_at, job_id) < (%s, %s)
                    ORDER BY created_at DESC, job_id DESC
                    LIMIT %s
                    """,
                    (workspace_id, cur_dt, cur_id, lim + 1),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT job_id, workspace_id, filename, created_by, owner_id,
                           created_at, expires_at, share_token,
                           COALESCE(summary_context->'metrics_applied', '[]'::jsonb)
                    FROM autolysis_reports
                    WHERE workspace_id = %s AND expires_at > NOW()
                    ORDER BY created_at DESC, job_id DESC
                    LIMIT %s
                    """,
                    (workspace_id, lim + 1),
                ).fetchall()
        has_more = len(rows) > lim
        rows = rows[:lim]
        items = [
            _report_summary_from_dict(
                {
                    "job_id": r[0], "workspace_id": r[1], "filename": r[2],
                    "created_by": r[3] or r[4], "owner_id": r[4],
                    "created_at": r[5].isoformat(), "expires_at": r[6].isoformat(),
                    "share_token": r[7] or "",
                },
                metrics_applied=r[8] if isinstance(r[8], list) else [],
            )
            for r in rows
        ]
        next_cur = _encode_cursor(items[-1]["created_at"], items[-1]["job_id"]) if has_more and items else None
        return items, next_cur

    now = datetime.now(timezone.utc)
    records = []
    for rec in list(_mock_store.get("reports", {}).values()):
        if rec.get("workspace_id") != workspace_id:
            continue
        exp = rec.get("expires_at")
        if exp:
            try:
                if datetime.fromisoformat(exp) <= now:
                    continue
            except (TypeError, ValueError):
                pass
        c_iso = rec.get("created_at") or ""
        try:
            c_dt = datetime.fromisoformat(c_iso)
        except (TypeError, ValueError):
            c_dt = now
        jid = rec.get("id") or ""
        if cur_dt is not None and cur_id is not None and (c_dt, jid) >= (cur_dt, cur_id):
            continue
        records.append((c_dt, jid, rec))
    records.sort(key=lambda t: (t[0], t[1]), reverse=True)
    has_more = len(records) > lim
    page = records[:lim]
    items = [_report_summary_from_dict(r) for _, _, r in page]
    next_cur = _encode_cursor(items[-1]["created_at"], items[-1]["job_id"]) if has_more and items else None
    return items, next_cur


def count_reports_shortened_by_retention(workspace_id: str, new_days: int) -> int:
    pool = _get_postgres_pool()
    if pool:
        with pool.connection() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) FROM autolysis_reports
                WHERE workspace_id = %s AND expires_at > NOW()
                  AND expires_at > created_at + make_interval(days => %s)
                """,
                (workspace_id, int(new_days)),
            ).fetchone()
        return int(row[0] if row else 0)
    now = datetime.now(timezone.utc)
    cnt = 0
    for rec in list(_mock_store.get("reports", {}).values()):
        if rec.get("workspace_id") != workspace_id:
            continue
        try:
            c_dt = datetime.fromisoformat(rec["created_at"])
            e_dt = datetime.fromisoformat(rec["expires_at"])
            if e_dt > now and e_dt > c_dt + timedelta(days=int(new_days)):
                cnt += 1
        except Exception:
            pass
    return cnt


def shorten_workspace_reports_retention(workspace_id: str, new_days: int) -> int:
    pool = _get_postgres_pool()
    if pool:
        with pool.connection() as conn:
            cur = conn.execute(
                """
                UPDATE autolysis_reports
                SET expires_at = LEAST(expires_at, created_at + make_interval(days => %s))
                WHERE workspace_id = %s AND expires_at > NOW()
                  AND expires_at > created_at + make_interval(days => %s)
                """,
                (int(new_days), workspace_id, int(new_days)),
            )
            conn.execute(
                """
                UPDATE autolysis_jobs
                SET expires_at = LEAST(expires_at, created_at + make_interval(days => %s))
                WHERE workspace_id = %s AND expires_at > NOW()
                  AND expires_at > created_at + make_interval(days => %s)
                """,
                (int(new_days), workspace_id, int(new_days)),
            )
            return cur.rowcount
    now = datetime.now(timezone.utc)
    updated = 0
    for store_name in ("reports", "jobs"):
        for rec in list(_mock_store.get(store_name, {}).values()):
            if rec.get("workspace_id") != workspace_id:
                continue
            try:
                c_dt = datetime.fromisoformat(rec["created_at"])
                e_dt = datetime.fromisoformat(rec["expires_at"])
                target = c_dt + timedelta(days=int(new_days))
                if e_dt > now and e_dt > target:
                    rec["expires_at"] = min(e_dt, target).isoformat()
                    if store_name == "reports":
                        updated += 1
            except Exception:
                pass
    return updated


def _generate_share_token(length: int = 16) -> str:
    alphabet = string.ascii_lowercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))
