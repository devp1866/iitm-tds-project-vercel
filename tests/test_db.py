from models import db


def test_save_report_uses_transient_state_without_dataset_payload(monkeypatch):
    monkeypatch.setattr(db, "_get_db", lambda: None)
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    monkeypatch.setenv("REPORT_SHARING_ENABLED", "false")
    db._mock_store.clear()

    token = db.save_report(
        "job-small",
        {"filename": "data.csv", "context": {}, "charts": [], "df_parquet": "parquet"},
    )

    report = db.get_report_by_job("job-small")
    # df_parquet is stored in the transient report for agent mode
    assert report["df_parquet"] == "parquet"
    assert token == ""
    assert db.get_report_by_job("job-small")["id"] == "job-small"


def test_job_and_report_are_owner_scoped(monkeypatch):
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    db._mock_store.clear()

    db.create_job("owned-job", "data.csv", "csv", owner_id="user-a")
    db.save_report("owned-job", {"filename": "data.csv"}, owner_id="user-a")

    assert db.get_job("owned-job", "user-a") is not None
    assert db.get_job("owned-job", "user-b") is None
    assert db.get_report_by_job("owned-job", "user-a") is not None
    assert db.get_report_by_job("owned-job", "user-b") is None
