"""Tests for pluggable transactional email providers in services/email_service.py."""

from __future__ import annotations

from unittest.mock import MagicMock

import requests

from services.email_service import render_digest_email_html, send_transactional_email


def test_render_digest_email_html_escapes_html():
    out = render_digest_email_html("<script>x</script>", "line1\n<b>bold</b>")
    assert "<script>" not in out
    assert "&lt;script&gt;x&lt;/script&gt;" in out
    assert "&lt;b&gt;bold&lt;/b&gt;" in out
    assert "<br>" in out


def test_send_transactional_rejects_crlf_and_bad_email():
    ok, msg = send_transactional_email("bad\r\n@example.com", "Digest", "<p>hi</p>")
    assert ok is False
    assert "control" in msg.lower()

    ok, msg = send_transactional_email("user@example.com", "Bad\nSubject", "<p>hi</p>")
    assert ok is False
    assert "control" in msg.lower()

    ok, msg = send_transactional_email("not-an-email", "Digest", "<p>hi</p>")
    assert ok is False


def test_send_transactional_resend_provider(monkeypatch):
    monkeypatch.setenv("EMAIL_PROVIDER", "resend")
    monkeypatch.setenv("EMAIL_FROM", "Autolysis <noreply@autolysis.app>")
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    ok, msg = send_transactional_email("team@example.com", "Weekly Digest", "<p>ok</p>")
    assert ok is False and "RESEND_API_KEY" in msg

    monkeypatch.setenv("RESEND_API_KEY", "re_test_dummy")
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        resp = MagicMock()
        resp.status_code = 200
        return resp

    monkeypatch.setattr("services.email_service.requests.post", fake_post)
    ok, _ = send_transactional_email("team@example.com", "Weekly Digest", "<p>ok</p>", "ok")
    assert ok is True
    assert captured["url"] == "https://api.resend.com/emails"
    assert captured["headers"]["Authorization"] == "Bearer re_test_dummy"
    assert captured["json"]["to"] == ["team@example.com"]
    assert captured["timeout"] == 10


def test_send_transactional_brevo_provider_and_errors(monkeypatch):
    monkeypatch.setenv("EMAIL_PROVIDER", "brevo")
    monkeypatch.setenv("EMAIL_FROM", "Autolysis <noreply@autolysis.app>")
    monkeypatch.setenv("BREVO_API_KEY", "xkeysib_test_dummy")

    def fake_post(url, headers=None, json=None, timeout=None):
        assert url == "https://api.brevo.com/v3/smtp/email"
        assert headers["api-key"] == "xkeysib_test_dummy"
        assert json["sender"]["email"] == "noreply@autolysis.app"
        resp = MagicMock()
        resp.status_code = 201
        return resp

    monkeypatch.setattr("services.email_service.requests.post", fake_post)
    ok, _ = send_transactional_email("team@example.com", "Weekly", "<p>hi</p>", "hi")
    assert ok is True

    def fake_timeout(*args, **kwargs):
        raise requests.exceptions.Timeout()

    monkeypatch.setattr("services.email_service.requests.post", fake_timeout)
    ok, msg = send_transactional_email("team@example.com", "Weekly", "<p>hi</p>", "hi")
    assert ok is False and "timed out" in msg.lower()

    monkeypatch.setenv("EMAIL_PROVIDER", "unknown_vendor")
    ok, msg = send_transactional_email("team@example.com", "Weekly", "<p>hi</p>", "hi")
    assert ok is False and "unsupported" in msg.lower()
