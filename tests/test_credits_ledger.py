"""Phase 4 tests for Report Pack credits ledger, concurrency safety, and zero-error-penalty refunds."""

import io
import os
import subprocess
import sys
import threading
from unittest.mock import patch

from app import app
from jobs.job_queue import JobCapacityError, _run_analysis_job
from models import db
from models.repositories import (
    PLAN_LIMITS,
    billing_repo,
    delete_user_data,
    reset_memory_repositories,
    usage_repo,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_alembic_0005_upgrade_and_downgrade_sql():
    env = os.environ.copy()
    env["DATABASE_URL"] = "postgresql://user:pass@localhost:5432/autolysis_test"
    up = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "0004_v3_phase3_metrics:0005_v3_phase4_billing", "--sql"],
        cwd=ROOT_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CREATE TABLE autolysis_subscriptions" in up.stdout
    assert "CREATE TABLE autolysis_report_credits_ledger" in up.stdout
    assert "CREATE TABLE autolysis_payment_events" in up.stdout
    assert "autolysis_credits_owner_idx" in up.stdout

    down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0005_v3_phase4_billing:0004_v3_phase3_metrics", "--sql"],
        cwd=ROOT_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DROP TABLE autolysis_payment_events" in down.stdout
    assert "DROP TABLE autolysis_report_credits_ledger" in down.stdout
    assert "DROP TABLE autolysis_subscriptions" in down.stdout


def test_concurrent_double_submit_cannot_double_spend_last_credit():
    reset_memory_repositories()
    billing_repo.grant_credits("u_race", 1, reason="purchase_report_pack", payment_ref="pay_race_1")

    n_threads = 8
    barrier = threading.Barrier(n_threads)
    results = []
    lock = threading.Lock()

    def worker(idx: int):
        barrier.wait()
        res = billing_repo.reserve_job_credit("u_race", f"job-race-{idx}")
        with lock:
            results.append(res)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    winners = [r for r in results if r["reserved"]]
    losers = [r for r in results if not r["reserved"]]
    assert len(winners) == 1
    assert len(losers) == n_threads - 1
    assert all(r["mode"] == "insufficient" for r in losers)
    assert billing_repo.get_credit_balance("u_race") == 0


def test_failed_cancelled_and_committed_jobs_preserve_zero_error_penalty(monkeypatch):
    reset_memory_repositories()
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    monkeypatch.setenv("BILLING_ENABLED", "true")
    uid = "local-dev"
    billing_repo.grant_credits(uid, 5, reason="purchase_report_pack", payment_ref="pay_1")

    ent = billing_repo.get_entitlement(uid)
    assert ent["plan_tier"] == "report_pack"
    assert ent["unbranded_exports"] is True
    assert ent["report_credits_balance"] == 5

    # 1. Failed analysis job automatically refunds its reserved credit (net 0).
    res_err = billing_repo.reserve_job_credit(uid, "job_fail_1")
    assert res_err["reserved"] is True
    assert billing_repo.get_credit_balance(uid) == 4
    db.create_job("job_fail_1", "broken.csv", "csv", owner_id=uid)
    with patch("jobs.job_queue.read_dataset", side_effect=RuntimeError("corrupt CSV")):
        _run_analysis_job(
            "job_fail_1",
            "nonexistent.csv",
            "broken.csv",
            "csv",
            owner_id=uid,
            reserved_credit=True,
        )
    assert billing_repo.get_credit_balance(uid) == 5

    # 2. Cancelled job via DELETE /job/<id> refunds reserved credit (net 0).
    res_can = billing_repo.reserve_job_credit(uid, "job_cancel_1")
    assert res_can["reserved"] is True
    assert billing_repo.get_credit_balance(uid) == 4
    db.create_job("job_cancel_1", "slow.csv", "csv", owner_id=uid)
    del_resp = app.test_client().delete("/job/job_cancel_1")
    assert del_resp.status_code == 200
    assert billing_repo.get_credit_balance(uid) == 5

    # 3. Committed job stays net -1 and cannot be double-refunded.
    res_ok = billing_repo.reserve_job_credit(uid, "job_ok_1")
    assert res_ok["reserved"] is True
    assert billing_repo.commit_job_credit(uid, "job_ok_1") is True
    assert billing_repo.refund_job_credit(uid, "job_ok_1", "refund_job_error") is False
    assert billing_repo.get_credit_balance(uid) == 4


def test_usage_endpoint_uses_real_entitlement_and_ignores_spoof(monkeypatch):
    reset_memory_repositories()
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    client = app.test_client()

    r_free = client.get("/api/v1/usage?tier=enterprise")
    assert r_free.status_code == 200
    body_free = r_free.get_json()
    assert body_free["plan_tier"] == "free"
    assert body_free["unbranded_exports"] is False
    assert body_free["report_credits_balance"] == 0
    assert body_free["report_credits_ledger"] == []

    billing_repo.grant_credits("local-dev", 5, reason="purchase_report_pack", payment_ref="pay_pack_9")
    r_pack = client.get("/api/v1/usage?tier=free")
    assert r_pack.status_code == 200
    body_pack = r_pack.get_json()
    assert body_pack["plan_tier"] == "report_pack"
    assert body_pack["unbranded_exports"] is True
    assert body_pack["report_credits_balance"] == 5
    assert len(body_pack["report_credits_ledger"]) == 1
    assert body_pack["available_tiers"]["report_pack"]["credits"] == 5

    # GDPR account deletion clears billing state cleanly.
    delete_user_data("local-dev")
    assert billing_repo.get_credit_balance("local-dev") == 0
    assert billing_repo.get_entitlement("local-dev")["plan_tier"] == "free"


def test_submit_enforces_quota_and_refunds_on_capacity_error(monkeypatch):
    reset_memory_repositories()
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    uid = "local-dev"
    client = app.test_client()

    # Exhaust free monthly quota (25 jobs).
    for _ in range(PLAN_LIMITS["free"]["monthly_jobs"]):
        usage_repo.record_job_usage(uid)

    # With BILLING_ENABLED=true and 0 credits -> 402 Payment Required.
    monkeypatch.setenv("BILLING_ENABLED", "true")
    r_blocked = client.post(
        "/submit",
        data={"file": (io.BytesIO(b"a,b\n1,2\n"), "sample.csv")},
        content_type="multipart/form-data",
    )
    assert r_blocked.status_code == 402
    assert r_blocked.get_json()["code"] == "quota_exceeded"

    # With 1 credit and JobCapacityError -> 429 AND credit refunded back to 1.
    billing_repo.grant_credits(uid, 1, reason="purchase_report_pack", payment_ref="pay_cap")
    with patch("app.submit_job", side_effect=JobCapacityError("Server busy")):
        r_cap = client.post(
            "/submit",
            data={"file": (io.BytesIO(b"a,b\n1,2\n"), "sample.csv")},
            content_type="multipart/form-data",
        )
    assert r_cap.status_code == 429
    assert billing_repo.get_credit_balance(uid) == 1

    # With BILLING_ENABLED=false (portfolio dry-run) -> submit is NOT blocked.
    monkeypatch.setenv("BILLING_ENABLED", "false")
    with patch("app.submit_job", return_value="dry-run-job-id"):
        r_dry = client.post(
            "/submit",
            data={"file": (io.BytesIO(b"a,b\n1,2\n"), "sample.csv")},
            content_type="multipart/form-data",
        )
    assert r_dry.status_code == 202
