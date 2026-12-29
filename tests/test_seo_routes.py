"""Phase 2 tests for localized SEO landing routes, sitemap, samples, and eval card honesty."""

from __future__ import annotations

import json
import re

from app import SEO_USECASES, app


def test_all_six_seo_routes_render_with_metadata_and_sitemap():
    client = app.test_client()
    sitemap = client.get("/sitemap.xml").get_data(as_text=True)
    robots = client.get("/robots.txt").get_data(as_text=True)

    for cfg in SEO_USECASES.values():
        res = client.get(cfg["path"])
        assert res.status_code == 200, cfg["path"]
        html = res.get_data(as_text=True)
        assert f'lang="{cfg["lang"]}"' in html
        assert f'dir="{cfg["dir"]}"' in html
        assert 'rel="canonical"' in html
        assert 'hreflang="ar"' in html
        assert 'hreflang="hi"' in html
        assert cfg["path"] in sitemap
        assert f"Allow: {cfg['path']}" in robots
        # Ensure every JSON-LD block parses cleanly and includes a WebPage block
        blocks = re.findall(r'<script type="application/ld\+json">(.*?)</script>', html, re.S)
        parsed_blocks = [json.loads(b.strip()) for b in blocks]
        webpages = [p for p in parsed_blocks if p.get("@type") == "WebPage"]
        assert len(webpages) == 1, f"Missing WebPage JSON-LD on {cfg['path']}"
        assert webpages[0]["inLanguage"] == cfg["lang"]


def test_regional_sample_presets_and_submit_validation(monkeypatch):
    client = app.test_client()
    for preset, marker in (
        ("saas_orders", "order_date"),
        ("hindi_retail", "FY2025-26"),
        ("arabic_sales", "1446 AH"),
    ):
        r = client.get(f"/sample/{preset}")
        assert r.status_code == 200
        assert "text/csv" in r.content_type
        assert marker in r.get_data(as_text=True)

    assert client.get("/sample/../../etc/passwd").status_code == 404
    assert client.get("/sample/nonexistent").status_code == 404

    monkeypatch.setenv("ALLOW_GUEST_DEMO", "true")
    r_bad = client.post("/submit/demo", json={"preset": "evil_preset"})
    assert r_bad.status_code == 400


def test_home_proof_strip_and_about_benchmark_are_honest(monkeypatch):
    monkeypatch.setenv("GEMINI_BACKEND", "aistudio")
    monkeypatch.setenv("GEMINI_PAID_TIER", "false")
    client = app.test_client()

    home = client.get("/").get_data(as_text=True)
    assert "Auditable, zero-raw-row AI data analysis" in home
    assert "proof-strip" in home
    assert "AI Studio Free Tier (Training Terms Apply)" in home
    assert "zero_error_penalty: true" in home
    assert "Export" in home and "export-pptx-btn" in home
    assert "currency-select" in home
    assert "PptxGenJS" not in home  # 0 KB loaded on landing page

    about = client.get("/about").get_data(as_text=True)
    assert "Verified Accuracy Benchmark" in about
    assert "Live eval pending" in about or ("Verified run" in about and "Hallucination rate" in about)
