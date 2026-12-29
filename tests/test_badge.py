"""Phase 5 tests for /badge/<token>.svg, /receipt/<token>, XML escaping, and revocation."""

from app import app
from models import db
from services.badge import build_receipt_data, render_verified_badge_svg


def _seed_shared_report(monkeypatch, job_id: str, execution_mode: str = "fast", filename: str = "sales.csv"):
    monkeypatch.setenv("REPORT_SHARING_ENABLED", "true")
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    db._mock_store.clear()

    db.create_job(job_id, filename, "csv", owner_id="u_badge")
    tok = db.save_report(
        job_id,
        {
            "filename": filename,
            "readme": "# Report\n\nAll numbers verified.",
            "charts": [],
            "context": {
                "filename": filename,
                "shape": {"rows": 120, "cols": 4},
                "columns": ["a", "b"],
                "execution_mode": execution_mode,
            },
            "column_info": {},
            "anomaly_data": {},
        },
        owner_id="u_badge",
    )
    db.update_job_status(job_id, "done", progress=100, progress_label="Done")
    return tok


def test_badge_svg_reflects_true_execution_mode_and_escapes_xml(monkeypatch):
    tok_fast = _seed_shared_report(monkeypatch, "job_b1", execution_mode="fast")
    client = app.test_client()
    r = client.get(f"/badge/{tok_fast}.svg")
    assert r.status_code == 200
    assert "image/svg+xml" in r.content_type
    svg = r.get_data(as_text=True)
    assert "0 raw rows to LLM" in svg
    assert "120r" in svg

    tok_agent = _seed_shared_report(monkeypatch, "job_b2", execution_mode="agent")
    svg_agent = client.get(f"/badge/{tok_agent}.svg").get_data(as_text=True)
    assert "0 raw rows to LLM" not in svg_agent
    assert "Verified Stats" in svg_agent

    # Verify XML escaping against XSS injection in receipt fields
    xss_receipt = build_receipt_data(
        {"filename": '<script>alert(1)</script>', "summary_context": '{"shape":{"rows":5,"cols":1},"execution_mode":"fast"}', "readme": ""},
        "tok_xss",
        "https://example.com",
    )
    svg_xss = render_verified_badge_svg(xss_receipt)
    assert "<script>" not in svg_xss


def test_receipt_and_badge_return_404_when_revoked(monkeypatch):
    tok = _seed_shared_report(monkeypatch, "job_b3", execution_mode="local_sql")
    client = app.test_client()
    assert client.get(f"/receipt/{tok}").status_code == 200
    assert client.get(f"/badge/{tok}.svg").status_code == 200

    # Revoke report -> token invalid -> 404
    from models.repositories import revoke_report
    assert revoke_report("job_b3", "u_badge") is True
    assert client.get(f"/badge/{tok}.svg").status_code == 404
    assert client.get(f"/receipt/{tok}").status_code == 404


def test_paid_zero_training_env_swap_updates_privacy_receipt_and_badge(monkeypatch):
    """Flipping GEMINI_PAID_TIER / GEMINI_BACKEND updates /privacy, /receipt, and /badge dynamically."""
    tok = _seed_shared_report(monkeypatch, "job_tier_1", execution_mode="fast")
    client = app.test_client()

    monkeypatch.setenv("GEMINI_BACKEND", "aistudio")
    monkeypatch.setenv("GEMINI_PAID_TIER", "false")
    priv_free = client.get("/privacy").get_data(as_text=True)
    rec_free = client.get(f"/receipt/{tok}").get_data(as_text=True)
    svg_free = client.get(f"/badge/{tok}.svg").get_data(as_text=True)
    assert "Free-tier API notice" in priv_free
    assert "AI Studio Free Tier" in rec_free
    assert "AI Studio Free Tier" in svg_free

    monkeypatch.setenv("GEMINI_PAID_TIER", "true")
    priv_paid = client.get("/privacy").get_data(as_text=True)
    rec_paid = client.get(f"/receipt/{tok}").get_data(as_text=True)
    svg_paid = client.get(f"/badge/{tok}.svg").get_data(as_text=True)
    assert "Free-tier API notice" not in priv_paid
    assert "Google AI Studio Paid Tier" in priv_paid
    assert "AI Studio Paid Tier (No Training)" in rec_paid
    assert "AI Studio Paid Tier (No Training)" in svg_paid

    monkeypatch.setenv("GEMINI_BACKEND", "vertex")
    monkeypatch.setenv("GEMINI_PAID_TIER", "false")
    priv_vtx = client.get("/privacy").get_data(as_text=True)
    rec_vtx = client.get(f"/receipt/{tok}").get_data(as_text=True)
    assert "Google Cloud Vertex AI" in priv_vtx
    assert "Vertex AI (Enterprise Terms)" in rec_vtx
