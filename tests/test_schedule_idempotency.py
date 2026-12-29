"""Tests for persistent schedule webhook idempotency (Postgres/Redis/memory)."""

from __future__ import annotations

import hashlib
import hmac
import json
import subprocess
import sys
import time
from unittest.mock import MagicMock

from app import app
from models import db
from models.repositories import reset_memory_repositories
from services import api_v1


def _signed_headers(secret: str, raw: bytes, idem_key: str) -> dict[str, str]:
    ts = str(int(time.time()))
    sig = hmac.new(secret.encode("utf-8"), f"{ts}.".encode("utf-8") + raw, hashlib.sha256).hexdigest()
    return {
        "Content-Type": "application/json",
        "X-Autolysis-Timestamp": ts,
        "X-Autolysis-Signature": f"sha256={sig}",
        "X-Autolysis-Idempotency-Key": idem_key,
    }


def test_alembic_0003_upgrade_and_downgrade_sql():
    up = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head", "--sql"], capture_output=True, text=True, check=False)
    assert up.returncode == 0, up.stderr
    assert "parquet_object_key" in up.stdout
    assert "autolysis_schedule_deliveries" in up.stdout

    down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0003_v3_phase1_storage:0002_phase5_connectors", "--sql"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert down.returncode == 0, down.stderr
    assert "DROP TABLE autolysis_schedule_deliveries" in down.stdout


def test_schedule_idempotency_postgres_claim_finalize_and_retry_release(monkeypatch):
    reset_memory_repositories()
    api_v1.reset_schedule_idempotency()
    monkeypatch.setenv("SCHEDULE_WEBHOOK_SECRET", "s" * 40)

    seen_rows: dict[tuple[str, str], str] = {}

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            res = MagicMock()
            norm = " ".join(sql.split())
            if norm.startswith("DELETE FROM autolysis_schedule_deliveries WHERE expires_at"):
                res.rowcount = 0
            elif norm.startswith("INSERT INTO autolysis_schedule_deliveries"):
                key = (params[0], params[1])
                if key in seen_rows:
                    res.rowcount = 0
                else:
                    seen_rows[key] = "in_flight"
                    res.rowcount = 1
            elif norm.startswith("UPDATE autolysis_schedule_deliveries SET status = 'sent'"):
                key = (params[0], params[1])
                seen_rows[key] = "sent"
                res.rowcount = 1
            elif norm.startswith("DELETE FROM autolysis_schedule_deliveries WHERE schedule_id"):
                key = (params[0], params[1])
                if seen_rows.get(key) == "in_flight":
                    seen_rows.pop(key, None)
                res.rowcount = 1
            return res

    fake_pool = MagicMock()
    fake_pool.connection.return_value = FakeConn()
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: fake_pool)

    # First call fails email send -> lease released so retry succeeds
    monkeypatch.setattr(api_v1, "send_transactional_email", lambda *a, **kw: (False, "temporary error"))
    raw = json.dumps({"recipient_email": "ops@example.com", "report_title": "Daily"}).encode("utf-8")
    client = app.test_client()

    r1 = client.post("/api/v1/schedules/sch_1/trigger", data=raw, headers=_signed_headers("s" * 40, raw, "idem-1"))
    assert r1.status_code == 200
    assert r1.get_json()["delivered"] is False
    assert ("sch_1", "idem-1") not in seen_rows

    # Retry succeeds and persists 'sent'
    monkeypatch.setattr(api_v1, "send_transactional_email", lambda *a, **kw: (True, "sent"))
    r2 = client.post("/api/v1/schedules/sch_1/trigger", data=raw, headers=_signed_headers("s" * 40, raw, "idem-1"))
    assert r2.status_code == 200
    assert r2.get_json()["delivered"] is True
    assert seen_rows[("sch_1", "idem-1")] == "sent"

    # Simulated restart (clear memory cache) — Postgres still deduplicates!
    api_v1.reset_schedule_idempotency()
    r3 = client.post("/api/v1/schedules/sch_1/trigger", data=raw, headers=_signed_headers("s" * 40, raw, "idem-1"))
    assert r3.status_code == 200
    assert r3.get_json()["status"] == "duplicate"


def test_schedule_idempotency_redis_fallback(monkeypatch):
    api_v1.reset_schedule_idempotency()
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)

    kv: dict[str, str] = {}
    fake_redis = MagicMock()
    fake_redis.set.side_effect = lambda k, v, nx=False, ex=None: (
        False if (nx and k in kv) else (kv.__setitem__(k, v) or True)
    )
    fake_redis.delete.side_effect = lambda k: kv.pop(k, None)
    monkeypatch.setattr(db, "_get_transient_redis", lambda: fake_redis)

    assert api_v1._claim_schedule_delivery("s1", "k1") == "claimed"
    assert api_v1._claim_schedule_delivery("s1", "k1") == "duplicate"
    api_v1._finalize_schedule_delivery("s1", "k1", delivered=False)
    assert api_v1._claim_schedule_delivery("s1", "k1") == "claimed"
    api_v1._finalize_schedule_delivery("s1", "k1", delivered=True)
    assert kv["autolysis:schedule_idem:s1:k1"] == "sent"
