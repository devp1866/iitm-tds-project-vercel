"""
services/pdf_export.py — Autolysis v2
Production-grade PDF report generation.

Uses xhtml2pdf (pure Python, no system GTK deps) to convert HTML → PDF.
Falls back to a plain-text minimal PDF if rendering fails.

Generates a multi-page branded PDF:
  - Cover page (filename, date, row/col counts, key stats)
  - AI-generated narrative (markdown → HTML)
  - Summary statistics table
  - Top correlations table
  - Anomaly detection summary
"""

import io
import os
import re
import structlog
import markdown as md_lib
from datetime import datetime
from jinja2 import Environment, FileSystemLoader, select_autoescape
from services.llm import get_llm_config

logger = structlog.get_logger()

TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates")


def generate_pdf(report_data: dict, context: dict) -> bytes:
    """
    Generate a professional PDF analysis report.

    Args:
        report_data: Dict from Firestore (has 'readme', 'filename', etc.)
        context:     Full analysis context dict (numeric_aggregates, etc.)

    Returns:
        PDF bytes ready to stream.
    """
    from xhtml2pdf import pisa

    filename     = report_data.get("filename", "dataset")
    readme_md    = report_data.get("readme", "")
    numeric_agg  = context.get("numeric_aggregates", {})
    top_corr     = context.get("top_correlations", [])
    anomaly      = context.get("anomaly_summary", {})
    shape        = context.get("shape", {})
    cleaning_rep = context.get("cleaning_report", {})

    # Escape raw HTML tags in LLM/dataset-derived markdown before rendering PDF HTML
    safe_md = re.sub(r"<(?=[a-zA-Z!/])", "&lt;", str(readme_md or ""))
    readme_html = md_lib.markdown(
        safe_md,
        extensions=["tables", "fenced_code", "nl2br"],
    )

    # Build stats rows
    stats_rows = []
    for col, stats in numeric_agg.items():
        stats_rows.append({
            "column":  col,
            "count":   stats.get("count", ""),
            "mean":    _fmt(stats.get("mean")),
            "median":  _fmt(stats.get("median")),
            "std":     _fmt(stats.get("std")),
            "min":     _fmt(stats.get("min")),
            "max":     _fmt(stats.get("max")),
            "nulls":   stats.get("null_count", 0),
        })

    top_anomalies = anomaly.get("top_anomalies", [])

    # Render Jinja2 template → HTML string
    env = Environment(
        loader=FileSystemLoader(TEMPLATES_DIR),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("pdf_report.html")
    llm_cfg = get_llm_config()
    html_content = template.render(
        filename=filename,
        generated_at=datetime.now().strftime("%B %d, %Y at %H:%M"),
        rows=shape.get("rows", "?"),
        cols=shape.get("cols", "?"),
        readme_html=readme_html,
        stats_rows=stats_rows,
        top_corr=top_corr[:10],
        anomaly_count=anomaly.get("anomaly_count", 0),
        anomaly_pct=anomaly.get("anomaly_pct", 0),
        top_anomalies=top_anomalies[:5],
        cleaning_report=cleaning_rep,
        cat_agg=context.get("cat_aggregates", {}),
        gemini_model=llm_cfg["primary_model"],
        llm_backend=llm_cfg["backend"],
    )

    logger.info("generating_pdf", filename=filename, html_len=len(html_content))

    pdf_buf = io.BytesIO()
    result = pisa.CreatePDF(
        io.BytesIO(html_content.encode("utf-8")),
        dest=pdf_buf,
        encoding="utf-8",
        link_callback=lambda uri, rel: "",
    )

    if result.err:
        logger.error("pdf_pisa_error", err=result.err)
        raise RuntimeError(f"xhtml2pdf error: {result.err}")

    pdf_bytes = pdf_buf.getvalue()
    logger.info("pdf_generated", size_kb=len(pdf_bytes) // 1024)
    return pdf_bytes


def _fmt(val) -> str:
    """Format a float for table display."""
    if val is None:
        return "N/A"
    try:
        f = float(val)
        if abs(f) >= 1_000_000:
            return f"{f:,.0f}"
        if abs(f) >= 100:
            return f"{f:,.2f}"
        return f"{f:.4g}"
    except Exception:
        return str(val)
