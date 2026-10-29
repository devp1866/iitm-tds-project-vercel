"""
jobs/job_queue.py
Async job queue for Autolysis v2.

Local/VPS: Uses threading (in-memory job tracking).
State: Firestore (models/db.py) stores job status + final report.

Pipeline:
1. Read CSV → polars.DataFrame
2. Optional auto-clean
3. Statistical analysis (Polars-native)
4. ML: outliers, anomaly detection, clustering (NumPy/sklearn at boundary)
5. Plotly charts
6. LLM narrative (Gemini 2.0 Flash)
7. Save full report to Firestore
"""

import os
import io
import json
import uuid
import base64
import threading
import structlog
import polars as pl

from services.analysis import (
    read_dataset,
    get_column_info,
    detect_outliers_iqr,
    detect_anomalies_ml,
    perform_clustering,
    build_analysis_context,
    json_serializer,
    _numeric_cols,
)
from services.visualizations import generate_smart_charts
from services.llm import generate_story
from services.cleaning import auto_clean
from models.db import create_job, update_job_status, save_report

logger = structlog.get_logger()


# ─────────────────────────────────────────────────────────────────────────────
# UPSTASH REDIS (optional — for Vercel-style ephemeral envs)
# ─────────────────────────────────────────────────────────────────────────────

_redis_client = None


def _get_redis():
    """Lazy-init Upstash Redis client. Returns None if not configured."""
    global _redis_client
    if _redis_client is not None:
        return _redis_client

    url   = os.getenv("UPSTASH_REDIS_URL")
    token = os.getenv("UPSTASH_REDIS_TOKEN")
    if not url or not token:
        return None

    try:
        from upstash_redis import Redis
        _redis_client = Redis(url=url, token=token)
        logger.info("upstash_redis_connected")
        return _redis_client
    except Exception as e:
        logger.warning("upstash_redis_failed", error=str(e))
        return None


# ─────────────────────────────────────────────────────────────────────────────
# JOB SUBMISSION
# ─────────────────────────────────────────────────────────────────────────────

def submit_job(
    file_path: str,
    filename: str,
    file_ext: str,
    enable_cleaning: bool = False,
) -> str:
    """
    Submit a new analysis job. Returns job_id immediately.
    Processing runs in a background thread.
    """
    job_id = str(uuid.uuid4())
    create_job(job_id, filename, file_ext)

    thread = threading.Thread(
        target=_run_analysis_job,
        args=(job_id, file_path, filename, file_ext, enable_cleaning),
        daemon=True,
    )
    thread.start()
    logger.info("job_submitted", job_id=job_id, filename=filename, cleaning=enable_cleaning)
    return job_id


# ─────────────────────────────────────────────────────────────────────────────
# JOB RUNNER  (background thread)
# ─────────────────────────────────────────────────────────────────────────────

def _run_analysis_job(
    job_id: str,
    file_path: str,
    filename: str,
    file_ext: str,
    enable_cleaning: bool = False,
):
    """Full analysis pipeline. Runs in a background daemon thread."""
    try:
        # ── Stage 1: Read dataset ──────────────────────────────────────────
        _progress(job_id, 5, "Reading dataset...")
        df: pl.DataFrame = read_dataset(file_path, file_ext)

        # ── Stage 1b: Optional auto-cleaning ──────────────────────────────
        cleaning_report: dict = {}
        if enable_cleaning:
            _progress(job_id, 12, "Auto-cleaning data...")
            df, cleaning_report = auto_clean(df)
            logger.info(
                "cleaning_applied",
                job_id=job_id,
                actions=len(cleaning_report.get("actions", [])),
            )

        # ── Stage 2: Column info ───────────────────────────────────────────
        _progress(job_id, 20, "Computing column statistics...")
        column_info = get_column_info(df)

        # ── Stage 3: Outlier detection ─────────────────────────────────────
        _progress(job_id, 35, "Detecting outliers...")
        outliers = detect_outliers_iqr(df)

        # ── Stage 4: ML Anomaly detection ─────────────────────────────────
        _progress(job_id, 50, "Running anomaly detection...")
        anomaly_data = detect_anomalies_ml(df)

        # ── Stage 5: Clustering ────────────────────────────────────────────
        _progress(job_id, 60, "Clustering data...")
        clustering = perform_clustering(df)

        # ── Stage 6: Build LLM context ─────────────────────────────────────
        _progress(job_id, 65, "Building analysis context...")
        context = build_analysis_context(
            df, column_info, outliers, anomaly_data, clustering, filename
        )
        if cleaning_report:
            context["cleaning_report"] = cleaning_report

        # ── Stage 7: Charts  ───────────────────────────────────────────────
        _progress(job_id, 75, "Generating interactive charts...")
        charts = generate_smart_charts(df, anomaly_data)

        # ── Stage 8: LLM Narrative ─────────────────────────────────────────
        _progress(job_id, 85, "Generating AI narrative...")
        readme = generate_story(context)
        readme_full = _build_full_readme(readme, df, filename, anomaly_data)

        # ── Stage 8b: Serialize DataFrame for agent access ─────────────────
        # Stored as base64 Parquet so the LangChain agent can run real queries
        try:
            buf = io.BytesIO()
            df.write_parquet(buf)
            df_parquet_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception as e:
            logger.warning("parquet_serialize_failed", error=str(e))
            df_parquet_b64 = None

        # ── Stage 9: Save to Firestore ─────────────────────────────────────
        _progress(job_id, 95, "Saving report...")
        report_data = {
            "filename":    filename,
            "readme":      readme_full,
            "charts":      charts,
            "context":     context,
            "column_info": column_info,
            "anomaly_data": anomaly_data,
            "df_parquet":  df_parquet_b64,   # for /chat/agent
        }
        share_token = save_report(job_id, report_data)

        update_job_status(
            job_id, "done", progress=100, progress_label="Analysis complete!"
        )
        logger.info("job_completed", job_id=job_id, share_token=share_token)

    except Exception as e:
        logger.error("job_failed", job_id=job_id, error=str(e))
        update_job_status(job_id, "error", error_msg=str(e))

    finally:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _progress(job_id: str, pct: int, label: str):
    update_job_status(job_id, "running", progress=pct, progress_label=label)
    logger.debug("job_progress", job_id=job_id, pct=pct, label=label)


def _df_to_markdown(df: pl.DataFrame) -> str:
    """
    Render a Polars DataFrame as a GitHub-style markdown table.
    Truncates cell text to 50 chars to avoid layout breaks.
    """
    if df.is_empty():
        return "No data available."

    cols = df.columns
    header    = "| " + " | ".join(str(c) for c in cols) + " |"
    separator = "|" + "|".join(["---"] * len(cols)) + "|"

    rows = []
    for row_dict in df.to_dicts():
        vals = []
        for c in cols:
            v = str(row_dict[c]) if row_dict[c] is not None else ""
            v = v.replace("\n", " ").replace("|", "-")
            v = v[:50] + "…" if len(v) > 50 else v
            vals.append(v)
        rows.append("| " + " | ".join(vals) + " |")

    return "\n".join([header, separator] + rows)


def _build_full_readme(
    narrative: str,
    df: pl.DataFrame,
    filename: str,
    anomaly_data: dict | None = None,
) -> str:
    """Combine LLM narrative + stats table into final markdown document."""
    md = f"# Analysis Report — `{filename}`\n\n"
    md += narrative + "\n\n"

    # Anomaly table
    if (
        anomaly_data
        and anomaly_data.get("top_anomalies")
        and anomaly_data.get("anomaly_count", 0) > 0
    ):
        md += "---\n\n## 🚨 Top Anomalies Detected\n\n"
        count = anomaly_data["anomaly_count"]
        pct   = anomaly_data.get("anomaly_pct", 0)
        md += (
            f"Isolation Forest detected **{count}** anomalies "
            f"(**{pct}%** of rows). Most extreme cases:\n\n"
        )
        try:
            top_df = pl.from_dicts(anomaly_data["top_anomalies"])
            md += _df_to_markdown(top_df) + "\n\n"
        except Exception:
            pass

    # Summary statistics (Polars describe)
    md += "---\n\n## 📊 Detailed Statistics\n\n"
    md += "### Summary Statistics\n"
    try:
        desc = df.describe()
        md += _df_to_markdown(desc) + "\n\n"
    except Exception:
        md += "_Stats unavailable._\n\n"

    # Missing values
    null_counts = {c: df[c].null_count() for c in df.columns if df[c].null_count() > 0}
    if null_counts:
        md += "### Missing Values\n"
        missing_df = pl.DataFrame({
            "Column": list(null_counts.keys()),
            "Missing Count": list(null_counts.values()),
        })
        md += _df_to_markdown(missing_df) + "\n\n"

    return md
