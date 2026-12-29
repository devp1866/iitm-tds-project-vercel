"""
services/email_service.py — Contact Form (Web3Forms) & Pluggable Transactional Email

Supports:
  - ``send_contact_email()`` via Web3Forms (for ``/contact`` form submissions).
  - ``send_transactional_email()`` via ``EMAIL_PROVIDER=web3forms|resend|brevo``
    using direct HTTPS REST requests (zero extra SDK dependencies, 10s timeout).
"""

from __future__ import annotations

import html
import os
import re
import requests
import structlog

logger = structlog.get_logger()

WEB3FORMS_URL = "https://api.web3forms.com/submit"
RESEND_EMAIL_URL = "https://api.resend.com/emails"
BREVO_EMAIL_URL = "https://api.brevo.com/v3/smtp/email"

_EMAIL_RE = re.compile(r"^[^\s@\r\n]+@[^\s@\r\n]+\.[^\s@\r\n]+$")
_HTTP_TIMEOUT_S = 10


def _validate_header_value(value: str, field: str, max_len: int) -> str:
    clean = str(value or "").strip()
    if "\r" in clean or "\n" in clean or "\x00" in clean:
        raise ValueError(f"Invalid control characters in email {field}.")
    if not clean or len(clean) > max_len:
        raise ValueError(f"Invalid email {field}.")
    return clean


def render_digest_email_html(title: str, summary: str) -> str:
    """Render an escaped, clean HTML body for scheduled digest emails."""
    safe_title = html.escape(str(title or "Autolysis Digest"))
    safe_summary = html.escape(str(summary or "")).replace("\n", "<br>")
    return (
        "<!doctype html><html><body style='font-family:Inter,Arial,sans-serif;"
        "background:#081119;color:#eaf3fa;padding:24px;'>"
        "<div style='max-width:600px;margin:0 auto;background:#0e1a26;"
        "border:1px solid #1f3347;border-radius:10px;padding:24px;'>"
        f"<h2 style='margin:0 0 12px;color:#38bdf8;'>{safe_title}</h2>"
        f"<p style='margin:0;line-height:1.6;color:#cbd5e1;'>{safe_summary}</p>"
        "<hr style='border:none;border-top:1px solid #1f3347;margin:20px 0;'>"
        "<p style='margin:0;font-size:12px;color:#94a3b8;'>Sent by Autolysis scheduled digests.</p>"
        "</div></body></html>"
    )


def render_invite_email_html(workspace_name: str, role: str, accept_url: str) -> str:
    """Render an escaped HTML invitation email for a team workspace."""
    safe_ws = html.escape(str(workspace_name or "Workspace"))
    safe_role = html.escape(str(role or "viewer"))
    safe_url = html.escape(str(accept_url or ""), quote=True)
    return (
        "<!doctype html><html><body style='font-family:Inter,Arial,sans-serif;"
        "background:#081119;color:#eaf3fa;padding:24px;'>"
        "<div style='max-width:600px;margin:0 auto;background:#0e1a26;"
        "border:1px solid #1f3347;border-radius:10px;padding:24px;'>"
        f"<h2 style='margin:0 0 12px;color:#8ecaff;'>You are invited to {safe_ws}</h2>"
        f"<p style='margin:0 0 16px;line-height:1.6;color:#cbd5e1;'>"
        f"You have been invited to join <strong>{safe_ws}</strong> on Autolysis with the "
        f"<strong>{safe_role}</strong> role. Sign in with this verified email address to review and accept.</p>"
        f"<p style='margin:0 0 20px;'><a href='{safe_url}' style='display:inline-block;"
        "background:#8ecaff;color:#081119;font-weight:700;padding:10px 18px;"
        "border-radius:8px;text-decoration:none;'>Review Invitation</a></p>"
        "<p style='margin:0;font-size:12px;color:#94a3b8;'>"
        "This link expires in 7 days. If you did not expect this invitation, you can safely ignore it.</p>"
        "</div></body></html>"
    )


def send_contact_email(name: str, email: str, message: str) -> tuple[bool, str]:
    """Send a contact form submission via Web3Forms."""
    key = os.getenv("WEB3FORMS_KEY")
    if not key:
        logger.warning("web3forms_key_missing")
        return False, "Email service is not configured. Please try again later."

    payload = {
        "access_key": key,
        "name": name,
        "email": email,
        "message": message,
        "subject": f"Autolysis Contact: Message from {name}",
        "from_name": "Autolysis Contact Form",
        "botcheck": "",
    }

    try:
        resp = requests.post(WEB3FORMS_URL, json=payload, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        if data.get("success"):
            logger.info("contact_email_sent")
            return True, "Your message has been sent successfully!"
        logger.warning("web3forms_failure", status=resp.status_code)
        return False, data.get("message", "Failed to send message. Please try again.")

    except requests.exceptions.Timeout:
        logger.error("web3forms_timeout")
        return False, "Request timed out. Please try again."
    except Exception as exc:
        logger.error("web3forms_error", error=type(exc).__name__)
        return False, "An error occurred. Please try again later."


def send_transactional_email(
    to_email: str,
    subject: str,
    html_body: str,
    text_body: str | None = None,
) -> tuple[bool, str]:
    """Send a transactional email using EMAIL_PROVIDER=web3forms|resend|brevo."""
    try:
        recipient = _validate_header_value(to_email, "recipient", 320)
        if not _EMAIL_RE.match(recipient):
            return False, "Invalid recipient email address."
        clean_subject = _validate_header_value(subject, "subject", 200)
    except ValueError as exc:
        return False, str(exc)

    provider = os.getenv("EMAIL_PROVIDER", "web3forms").strip().lower() or "web3forms"
    plain = text_body if text_body is not None else re.sub(r"<[^>]+>", "", html_body or "")

    if provider == "web3forms":
        return send_contact_email(clean_subject, recipient, plain[:4_000])

    sender = os.getenv("EMAIL_FROM", "").strip()
    if not sender or "\r" in sender or "\n" in sender:
        logger.warning("email_from_missing", provider=provider)
        return False, "EMAIL_FROM is not configured for transactional email."

    if provider == "resend":
        api_key = os.getenv("RESEND_API_KEY", "").strip()
        if not api_key:
            logger.warning("resend_api_key_missing")
            return False, "RESEND_API_KEY is not configured."
        try:
            resp = requests.post(
                RESEND_EMAIL_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "from": sender,
                    "to": [recipient],
                    "subject": clean_subject,
                    "html": html_body,
                    "text": plain,
                },
                timeout=_HTTP_TIMEOUT_S,
            )
            if 200 <= resp.status_code < 300:
                logger.info("transactional_email_sent", provider="resend")
                return True, "Email sent."
            logger.warning("resend_delivery_failed", status=resp.status_code)
            return False, f"Resend delivery failed (HTTP {resp.status_code})."
        except requests.exceptions.Timeout:
            logger.error("resend_timeout")
            return False, "Email provider request timed out."
        except Exception as exc:
            logger.error("resend_error", error=type(exc).__name__)
            return False, "Transactional email delivery failed."

    if provider == "brevo":
        api_key = os.getenv("BREVO_API_KEY", "").strip()
        if not api_key:
            logger.warning("brevo_api_key_missing")
            return False, "BREVO_API_KEY is not configured."
        sender_email = sender
        sender_name = "Autolysis"
        m = re.match(r"^(.*?)\s*<([^<>]+)>$", sender)
        if m:
            sender_name = m.group(1).strip().strip('"') or "Autolysis"
            sender_email = m.group(2).strip()
        if not _EMAIL_RE.match(sender_email):
            return False, "EMAIL_FROM must contain a valid sender email address."
        try:
            resp = requests.post(
                BREVO_EMAIL_URL,
                headers={"api-key": api_key, "Content-Type": "application/json"},
                json={
                    "sender": {"name": sender_name, "email": sender_email},
                    "to": [{"email": recipient}],
                    "subject": clean_subject,
                    "htmlContent": html_body,
                    "textContent": plain,
                },
                timeout=_HTTP_TIMEOUT_S,
            )
            if 200 <= resp.status_code < 300:
                logger.info("transactional_email_sent", provider="brevo")
                return True, "Email sent."
            logger.warning("brevo_delivery_failed", status=resp.status_code)
            return False, f"Brevo delivery failed (HTTP {resp.status_code})."
        except requests.exceptions.Timeout:
            logger.error("brevo_timeout")
            return False, "Email provider request timed out."
        except Exception as exc:
            logger.error("brevo_error", error=type(exc).__name__)
            return False, "Transactional email delivery failed."

    logger.warning("unsupported_email_provider", provider=provider[:32])
    return False, "Unsupported EMAIL_PROVIDER configuration."
