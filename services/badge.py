"""
services/badge.py — Autolysis v2 (Phase 5)
Signed audit receipt metadata & XML-safe embeddable "Autolysis Verified EDA" SVG badge.

Strict invariants:
  - Every dynamic string placed into SVG is XML-escaped via xml.sax.saxutils.escape().
  - "0 raw rows sent to LLM" is shown ONLY when execution_mode is aggregate-only
    ("fast" or "local_sql") — never when server Python agent mode ran.
"""

from __future__ import annotations

import hashlib
import html
import json
from typing import Any
from xml.sax.saxutils import escape as xml_escape


_ZERO_RAW_MODES = frozenset({"fast", "local_sql"})


def compute_recipe_hash(context: dict[str, Any]) -> str:
    """Return a deterministic short SHA-256 fingerprint of cleaning/analysis metadata."""
    cleaning = context.get("cleaning_report") if isinstance(context, dict) else {}
    recipe = cleaning.get("recipe") if isinstance(cleaning, dict) else {}
    payload = {
        "columns": context.get("columns", []) if isinstance(context, dict) else [],
        "shape": context.get("shape", {}) if isinstance(context, dict) else {},
        "recipe": recipe or {},
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def build_receipt_data(report: dict[str, Any], share_token: str, site_url: str) -> dict[str, Any]:
    """Assemble safe public audit receipt metadata from a shared report record."""
    try:
        context = json.loads(report.get("summary_context") or "{}")
    except Exception:
        context = {}
    if not isinstance(context, dict):
        context = {}

    shape = context.get("shape") if isinstance(context.get("shape"), dict) else {}
    rows_n = shape.get("rows")
    cols_n = shape.get("cols")

    execution_mode = str(context.get("execution_mode") or "fast").strip().lower()
    if execution_mode not in {"fast", "local_sql", "agent"}:
        execution_mode = "fast"
    zero_raw_rows = execution_mode in _ZERO_RAW_MODES

    readme = str(report.get("readme") or "")
    has_unverified = "unverified — check stats tab" in readme.lower()
    verification_label = "Flagged (check Stats tab)" if has_unverified else "Deterministic stats verified"

    recipe_hash = compute_recipe_hash(context)
    base = (site_url or "https://autolysis.onrender.com").rstrip("/")
    badge_url = f"{base}/badge/{share_token}.svg"
    receipt_url = f"{base}/receipt/{share_token}"

    from services.llm import get_llm_config
    llm_cfg = get_llm_config()
    model_id = llm_cfg["primary_model"]

    return {
        "filename": str(report.get("filename") or "dataset"),
        "share_token": share_token,
        "created_at": str(report.get("created_at") or ""),
        "rows_analyzed": rows_n if isinstance(rows_n, int) else None,
        "cols_analyzed": cols_n if isinstance(cols_n, int) else None,
        "recipe_hash": recipe_hash,
        "execution_mode": execution_mode,
        "zero_raw_rows_sent": zero_raw_rows,
        "model_id": model_id,
        "llm_backend": llm_cfg["backend"],
        "paid_zero_training_tier": llm_cfg["paid_zero_training_tier"],
        "ai_tier_label": llm_cfg["ai_tier_label"],
        "zdr_policy_url": llm_cfg["zdr_policy_url"],
        "verification_label": verification_label,
        "has_unverified_warning": has_unverified,
        "badge_url": badge_url,
        "receipt_url": receipt_url,
        "embed_md": f"[![Autolysis Verified EDA]({badge_url})]({receipt_url})",
        "embed_html": (
            f'<a href="{html.escape(receipt_url, quote=True)}">'
            f'<img src="{html.escape(badge_url, quote=True)}" alt="Autolysis Verified EDA"></a>'
        ),
    }


def render_verified_badge_svg(receipt: dict[str, Any]) -> str:
    """Render an XML-escaped flat SVG badge reflecting true execution mode."""
    left_label = "Autolysis EDA"
    if receipt.get("zero_raw_rows_sent"):
        right_label = "0 raw rows to LLM"
        right_color = "#0d9488"
    else:
        right_label = "Verified Stats"
        right_color = "#0284c7"

    if receipt.get("has_unverified_warning"):
        right_label = "Check Stats Tab"
        right_color = "#d97706"

    rows_n = receipt.get("rows_analyzed")
    if isinstance(rows_n, int) and rows_n >= 0:
        right_label = f"{right_label} · {rows_n:,}r"

    esc_left = xml_escape(left_label, {'"': "&quot;", "'": "&apos;"})
    esc_right = xml_escape(right_label, {'"': "&quot;", "'": "&apos;"})
    tier_note = str(receipt.get("ai_tier_label") or "").strip()
    aria_text = f"{left_label}: {right_label}" + (f" ({tier_note})" if tier_note else "")
    esc_aria = xml_escape(aria_text, {'"': "&quot;", "'": "&apos;"})

    left_w = max(92, len(left_label) * 7 + 16)
    right_w = max(124, len(right_label) * 6.8 + 20)
    total_w = int(round(left_w + right_w))
    left_x = left_w / 2
    right_x = left_w + right_w / 2

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="22" '
        f'role="img" aria-label="{esc_aria}">'
        f'<title>{esc_aria}</title>'
        f'<linearGradient id="s" x2="0" y2="100%">'
        f'<stop offset="0" stop-color="#fff" stop-opacity=".12"/>'
        f'<stop offset="1" stop-opacity=".12"/></linearGradient>'
        f'<clipPath id="r"><rect width="{total_w}" height="22" rx="4" fill="#fff"/></clipPath>'
        f'<g clip-path="url(#r)">'
        f'<rect width="{left_w}" height="22" fill="#0e1a26"/>'
        f'<rect x="{left_w}" width="{right_w}" height="22" fill="{right_color}"/>'
        f'<rect width="{total_w}" height="22" fill="url(#s)"/>'
        f'</g>'
        f'<g fill="#eaf3fa" text-anchor="middle" '
        f'font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">'
        f'<text x="{left_x:.1f}" y="15">{esc_left}</text>'
        f'<text x="{right_x:.1f}" y="15" font-weight="600">{esc_right}</text>'
        f'</g></svg>'
    )
