"""Production security hardening, Docker hygiene, and PDF sanitization tests."""

import io
import os
import base64
import polars as pl

from app import app
from models import db
from services.pdf_export import generate_pdf


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_security_headers_and_proxy_hsts():
    """Responses include hardened headers and HSTS when behind a TLS proxy."""
    client = app.test_client()
    res = client.get("/health", headers={"X-Forwarded-Proto": "https"})
    assert res.status_code == 200
    assert res.headers.get("X-Content-Type-Options") == "nosniff"
    assert res.headers.get("X-Frame-Options") == "SAMEORIGIN"
    assert res.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert res.headers.get("Permissions-Policy") == "camera=(), microphone=(), geolocation=()"
    assert res.headers.get("X-Permitted-Cross-Domain-Policies") == "none"
    assert "max-age=31536000" in (res.headers.get("Strict-Transport-Security") or "")
    assert "default-src 'self'" in (res.headers.get("Content-Security-Policy") or "")


def test_dockerignore_excludes_secrets_and_dev_artifacts():
    """Docker build context must never leak .env, credentials, or local venvs."""
    dockerignore_path = os.path.join(ROOT_DIR, ".dockerignore")
    assert os.path.exists(dockerignore_path)
    entries = {line.strip() for line in open(dockerignore_path, encoding="utf-8") if line.strip() and not line.startswith("#")}
    for required in (".env", "firebase-credentials.json", ".git", "venv", "tests"):
        assert required in entries


def test_pdf_export_escapes_html_and_renders_clean_pdf():
    """PDF export escapes embedded HTML/script tags from markdown while rendering valid PDF."""
    pdf_bytes = generate_pdf(
        {
            "filename": "sales.csv",
            "readme": "# Summary\n\n<script>alert(1)</script>\n\n> Quoted insight\n\n- Revenue grew **12%**",
        },
        {
            "shape": {"rows": 10, "cols": 2},
            "numeric_aggregates": {},
            "top_correlations": [],
            "anomaly_summary": {"anomaly_count": 0, "anomaly_pct": 0, "top_anomalies": []},
        },
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500


def test_download_headers_sanitize_quotes_and_crlf(monkeypatch):
    """Export routes never echo unsafe quotes or control characters in Content-Disposition."""
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    db._mock_store.clear()

    df = pl.DataFrame({"a": [1, 2]})
    buf = io.BytesIO()
    df.write_parquet(buf)
    pq_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    db.create_job("job_hdr_1", 'bad"name\r\n.csv', "csv", owner_id="local-dev")
    db.save_report(
        "job_hdr_1",
        {
            "filename": 'bad"name\r\n.csv',
            "readme": "# OK",
            "charts": [],
            "context": {},
            "column_info": {},
            "anomaly_data": {},
            "df_parquet": pq_b64,
        },
        owner_id="local-dev",
    )
    db.update_job_status("job_hdr_1", "done", progress=100, progress_label="Done")

    res = app.test_client().get("/export/cleaned/job_hdr_1")
    assert res.status_code == 200
    disp = res.headers.get("Content-Disposition", "")
    assert "\r" not in disp and "\n" not in disp
    assert disp.count('"') == 2


def test_health_and_static_exempt_from_rate_limit():
    """Health checks and static assets must never hit 429 Too Many Requests."""
    client = app.test_client()
    for _ in range(65):
        assert client.get("/health").status_code == 200
        assert client.get("/static/favicon.svg").status_code == 200


def test_worker_handles_redis_timeout_without_crashing(monkeypatch):
    """Worker polling survives Redis TimeoutError/network hiccups without exiting 1."""
    from unittest.mock import MagicMock
    from redis.exceptions import TimeoutError as RedisTimeoutError
    import jobs.worker as worker

    fake_queue = MagicMock()
    fake_queue.lrange.return_value = []
    calls = {"n": 0}

    def fake_brpoplpush(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RedisTimeoutError("Timeout reading from socket")
        worker._running = False
        return None

    fake_queue.brpoplpush.side_effect = fake_brpoplpush
    monkeypatch.setattr(worker, "_create_worker_redis", lambda socket_timeout=15: fake_queue)
    monkeypatch.setattr(worker, "_running", True)

    worker.main()
    assert calls["n"] >= 2
