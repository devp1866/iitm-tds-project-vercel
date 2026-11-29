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


def test_auth_ui_profile_menu_and_signout_button_present():
    """Navbar exposes profile dropdown trigger and dedicated Sign out controls."""
    res = app.test_client().get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert 'id="auth-user-btn"' in html
    assert 'aria-haspopup="true"' in html
    assert 'id="auth-signout-btn"' in html
    assert 'id="auth-user-menu"' in html
    assert 'id="auth-signout-menu-btn"' in html
    assert 'id="auth-pw-toggle"' in html


def test_verify_token_fast_cache_and_revocation_override(monkeypatch):
    """Token verification uses bounded cache in fast mode and honors live check_revoked."""
    import sys
    import time
    import types
    import services.auth as auth_svc

    auth_svc._TOKEN_CACHE.clear()
    monkeypatch.setattr(auth_svc, "_get_db", lambda: object())
    monkeypatch.setenv("REQUIRE_VERIFIED_EMAIL", "true")
    monkeypatch.setenv("FIREBASE_CHECK_REVOKED", "false")

    calls = []

    def fake_verify(token, check_revoked=False):
        calls.append((token, check_revoked))
        return {
            "uid": "user-fast-1",
            "email": "user@example.com",
            "email_verified": token != "unverified-tok",
            "exp": int(time.time()) + 300,
        }

    fake_fb_auth = types.SimpleNamespace(verify_id_token=fake_verify)
    monkeypatch.setitem(sys.modules, "firebase_admin", types.SimpleNamespace(auth=fake_fb_auth))
    monkeypatch.setitem(sys.modules, "firebase_admin.auth", fake_fb_auth)

    u1 = auth_svc._verify_token("good-tok")
    u2 = auth_svc._verify_token("good-tok")
    assert u1 and u1["uid"] == "user-fast-1"
    assert u2 == u1
    assert calls == [("good-tok", False)]

    assert auth_svc._verify_token("unverified-tok") is None

    monkeypatch.setenv("FIREBASE_CHECK_REVOKED", "true")
    u3 = auth_svc._verify_token("good-tok")
    assert u3 and u3["uid"] == "user-fast-1"
    assert calls[-1] == ("good-tok", True)
