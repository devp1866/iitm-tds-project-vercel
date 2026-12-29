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
6. LLM narrative (Gemini Flash-Lite)
7. Save full report to Firestore
"""

import os
import io
import gc
import json
import uuid
import time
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
from services.llm import compute_applied_metrics, generate_story, get_llm_config
from services.cleaning import auto_clean
from services.metrics import record_job_event
from services.storage import storage_repo
from models.db import create_job, get_job, update_job_status, save_report
from models.repositories import usage_repo, audit_repo, billing_repo, metrics_repo

MAX_WORKSPACE_REPORT_CHARTS_BYTES = 1_048_576

logger = structlog.get_logger()


class JobCapacityError(RuntimeError):
    """Raised when the in-process concurrency cap is reached on low-RAM hosts."""


_job_slot_lock = threading.Lock()
_active_jobs = 0


def _max_concurrent_jobs() -> int:
    try:
        return max(1, int(os.getenv("MAX_CONCURRENT_JOBS", "1")))
    except (TypeError, ValueError):
        return 1


def _try_acquire_job_slot() -> bool:
    global _active_jobs
    limit = _max_concurrent_jobs()
    with _job_slot_lock:
        if _active_jobs >= limit:
            return False
        _active_jobs += 1
        return True


def _release_job_slot() -> None:
    global _active_jobs
    with _job_slot_lock:
        _active_jobs = max(0, _active_jobs - 1)


# ─────────────────────────────────────────────────────────────────────────────
# UPSTASH REDIS (optional — for Vercel-style ephemeral envs)
# ─────────────────────────────────────────────────────────────────────────────

_redis_client = None
QUEUE_KEY = "autolysis:phase1:analysis_queue"
PROCESSING_QUEUE_KEY = "autolysis:phase1:analysis_processing"
WORKER_HEARTBEAT_KEY = "autolysis:phase1:worker_alive"
UPLOAD_TTL_SECONDS = int(os.getenv("TRANSIENT_TTL_SECONDS", "7200"))
MAX_QUEUED_UPLOAD_BYTES = int(os.getenv("MAX_QUEUED_UPLOAD_MB", "10")) * 1024 * 1024


def _get_redis():
    """Lazy-init Redis TCP client used by the optional worker queue."""
    global _redis_client
    if _redis_client is not None:
        return _redis_client

    url = os.getenv("UPSTASH_REDIS_TCP_URL", "")
    if not url.startswith(("redis://", "rediss://")):
        return None

    try:
        from redis import Redis
        _redis_client = Redis.from_url(url, decode_responses=True, socket_timeout=2)
        _redis_client.ping()
        logger.info("redis_queue_connected")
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
    owner_id: str = "local-dev",
    sheet_name: str | None = None,
    cleaning_recipe: dict | None = None,
    preflight_fixes: dict | None = None,
    job_id: str | None = None,
    reserved_credit: bool = False,
    workspace_id: str | None = None,
    save_mode: str = "ephemeral",
    apply_metrics: bool = True,
    expires_at=None,
) -> str:
    """
    Submit a new analysis job. Returns job_id immediately.
    Defaults to single-process thread mode (safe for 512 MB RAM) with a strict
    concurrency cap (MAX_CONCURRENT_JOBS). Uses Redis worker when explicitly
    configured via JOB_QUEUE_MODE=auto|redis and a live worker heartbeat exists.
    """
    job_id = (job_id or "").strip() or str(uuid.uuid4())
    eff_ws_id = workspace_id if (workspace_id and save_mode == "workspace") else None
    payload = {
        "job_id": job_id,
        "filename": filename,
        "file_ext": file_ext,
        "enable_cleaning": enable_cleaning,
        "owner_id": owner_id,
        "sheet_name": sheet_name,
        "cleaning_recipe": cleaning_recipe,
        "preflight_fixes": preflight_fixes,
        "reserved_credit": bool(reserved_credit),
        "workspace_id": eff_ws_id,
        "save_mode": save_mode,
        "apply_metrics": bool(apply_metrics),
        "expires_at": expires_at.isoformat() if hasattr(expires_at, "isoformat") else expires_at,
    }
    queue = _get_redis()
    queue_mode = os.getenv("JOB_QUEUE_MODE", "thread").lower()
    use_redis_worker = False
    if queue and queue_mode != "thread":
        if queue_mode == "redis":
            use_redis_worker = True
        else:
            try:
                use_redis_worker = bool(queue.exists(WORKER_HEARTBEAT_KEY))
            except Exception:
                use_redis_worker = False

    def _create_record():
        if owner_id == "local-dev" and eff_ws_id is None and expires_at is None:
            create_job(job_id, filename, file_ext)
        else:
            create_job(
                job_id,
                filename,
                file_ext,
                owner_id=owner_id,
                workspace_id=eff_ws_id,
                created_by=owner_id,
                expires_at=expires_at,
            )

    job_created = False
    if use_redis_worker:
        try:
            upload_size = os.path.getsize(file_path)
            if upload_size <= MAX_QUEUED_UPLOAD_BYTES:
                _create_record()
                job_created = True
                upload_key = f"autolysis:phase1:upload:{job_id}"
                with open(file_path, "rb") as handle:
                    encoded = base64.b64encode(handle.read()).decode("ascii")
                queue.setex(upload_key, UPLOAD_TTL_SECONDS, encoded)
                payload["upload_key"] = upload_key
                queue.rpush(QUEUE_KEY, json.dumps(payload))
                os.remove(file_path)
                record_job_event("submitted")
                logger.info("job_queued", job_id=job_id, filename=filename, cleaning=enable_cleaning)
                return job_id
            logger.info("queue_upload_too_large_thread_fallback", job_id=job_id, bytes=upload_size)
        except Exception as exc:
            logger.warning("queue_submit_failed_thread_fallback", job_id=job_id, error=str(exc)[:160])
    elif queue and queue_mode == "auto":
        logger.info("no_live_worker_thread_fallback", job_id=job_id)

    if not _try_acquire_job_slot():
        if job_created:
            update_job_status(
                job_id,
                "error",
                error_msg="Server is busy analyzing another dataset. Please wait a moment and try again.",
            )
        raise JobCapacityError(
            "Server is currently analyzing another dataset. Please wait a moment and try again."
        )

    try:
        if not job_created:
            _create_record()
        record_job_event("submitted")
        thread = threading.Thread(
            target=_run_analysis_job,
            args=(
                job_id, file_path, filename, file_ext, enable_cleaning, owner_id,
                sheet_name, True, cleaning_recipe, preflight_fixes, bool(reserved_credit),
                eff_ws_id, save_mode, bool(apply_metrics), expires_at,
            ),
            daemon=True,
        )
        thread.start()
    except Exception:
        _release_job_slot()
        raise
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
    owner_id: str = "local-dev",
    sheet_name: str | None = None,
    slot_held: bool = False,
    cleaning_recipe: dict | None = None,
    preflight_fixes: dict | None = None,
    reserved_credit: bool = False,
    workspace_id: str | None = None,
    save_mode: str = "ephemeral",
    apply_metrics: bool = True,
    expires_at=None,
):
    """Full analysis pipeline. Runs in a background daemon thread or worker."""
    started = time.perf_counter()
    df = None
    column_info = None
    outliers = None
    anomaly_data = None
    clustering = None
    context = None
    charts = None
    df_parquet_b64 = None
    report_data = None
    deadline = started + max(30, int(os.getenv("JOB_TIMEOUT_SECONDS", "300")))

    def _check_abort() -> bool:
        if time.perf_counter() > deadline:
            raise TimeoutError(f"Analysis exceeded {int(os.getenv('JOB_TIMEOUT_SECONDS', '300'))}s limit.")
        current = get_job(job_id)
        if current and current.get("status") == "cancelled":
            if reserved_credit:
                billing_repo.refund_job_credit(owner_id, job_id, "refund_job_cancelled")
            return True
        return False

    try:
        # ── Stage 1: Read dataset ──────────────────────────────────────────
        _progress(job_id, 5, "Reading dataset...")
        read_kwargs: dict = {}
        if sheet_name:
            read_kwargs["sheet_name"] = sheet_name
        if preflight_fixes is not None:
            read_kwargs["preflight_fixes"] = preflight_fixes
        df: pl.DataFrame = read_dataset(file_path, file_ext, **read_kwargs)
        if _check_abort():
            return

        # ── Stage 1b: Optional auto-cleaning ──────────────────────────────
        cleaning_report: dict = {}
        if enable_cleaning:
            _progress(job_id, 12, "Auto-cleaning data...")
            df, cleaning_report = (
                auto_clean(df, recipe=cleaning_recipe)
                if cleaning_recipe is not None
                else auto_clean(df)
            )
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
        context["execution_mode"] = "fast"
        if cleaning_report:
            context["cleaning_report"] = cleaning_report
        if workspace_id and apply_metrics:
            try:
                ws_metrics = metrics_repo.list_metrics(workspace_id, owner_id)
                if ws_metrics:
                    context["metric_definitions"] = ws_metrics
                    context["metrics_applied"] = compute_applied_metrics(ws_metrics, context.get("columns", []))
            except Exception as exc:
                logger.warning("workspace_metrics_load_skipped", workspace_id=workspace_id, error=str(exc)[:120])

        if _check_abort():
            return
        # ── Stage 7: Charts  ───────────────────────────────────────────────
        _progress(job_id, 75, "Generating interactive charts...")
        charts = generate_smart_charts(df, anomaly_data)

        if _check_abort():
            return
        # ── Stage 8: LLM Narrative ─────────────────────────────────────────
        _progress(job_id, 85, "Generating AI narrative...")
        readme = generate_story(context)
        readme_full = _build_full_readme(readme, df, filename, anomaly_data)

        # ── Stage 8b: Serialize DataFrame for agent access ─────────────────
        # Keep the optional agent payload small enough for Firestore's 1 MiB
        # document limit. Larger datasets still use the accurate stats chat.
        MAX_AGENT_PARQUET_BYTES = 650_000
        df_parquet_b64 = None
        parquet_object_key = None
        parquet_bytes_len = None
        if df.height <= 20_000 and df.width <= 100:
            try:
                buf = io.BytesIO()
                df.write_parquet(buf)
                parquet_bytes = buf.getvalue()
                if len(parquet_bytes) <= MAX_AGENT_PARQUET_BYTES:
                    df_parquet_b64 = base64.b64encode(parquet_bytes).decode("utf-8")
                else:
                    logger.info("agent_payload_skipped", job_id=job_id, bytes=len(parquet_bytes))
                # Store externally via storage abstraction only when persistent storage is enabled
                if os.getenv("ENABLE_PERSISTENT_STORAGE", "false").lower() == "true":
                    meta = storage_repo.put_object(
                        f"reports/{job_id}.parquet",
                        parquet_bytes,
                        content_type="application/octet-stream",
                    )
                    parquet_object_key = meta["key"]
                    parquet_bytes_len = meta["bytes"]
            except Exception as e:
                logger.warning("parquet_serialize_failed", error=str(e))
        else:
            logger.info("agent_payload_skipped", job_id=job_id, reason="dataset_size")

        if _check_abort():
            return
        # ── Stage 9: Save to Firestore ─────────────────────────────────────
        _progress(job_id, 95, "Saving report...")
        if workspace_id:
            try:
                charts_len = len(json.dumps(charts))
                if charts_len > MAX_WORKSPACE_REPORT_CHARTS_BYTES:
                    logger.warning("workspace_charts_capped", job_id=job_id, bytes=charts_len)
                    trimmed = []
                    for c in charts:
                        trimmed.append(c)
                        if len(json.dumps(trimmed)) > MAX_WORKSPACE_REPORT_CHARTS_BYTES:
                            trimmed.pop()
                            break
                    charts = trimmed
            except Exception:
                pass
        report_data = {
            "filename":    filename,
            "readme":      readme_full,
            "charts":      charts,
            "context":     context,
            "column_info": column_info,
            "anomaly_data": anomaly_data,
            "df_parquet":  df_parquet_b64,   # for /chat/agent
            "parquet_object_key": parquet_object_key,
            "parquet_bytes": parquet_bytes_len,
        }
        share_token = save_report(
            job_id,
            report_data,
            owner_id=owner_id,
            workspace_id=workspace_id,
            created_by=owner_id,
            expires_at=expires_at,
        )

        completed_transition = update_job_status(
            job_id, "done", progress=100, progress_label="Analysis complete!"
        )
        if not completed_transition:
            if reserved_credit:
                billing_repo.refund_job_credit(owner_id, job_id, "refund_job_cancelled")
            logger.info("job_complete_skipped_cancelled", job_id=job_id)
            return
        if reserved_credit:
            billing_repo.commit_job_credit(owner_id, job_id)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        record_job_event("completed", duration_ms=duration_ms)
        usage_repo.record_job_usage(owner_id, storage_bytes=len(df_parquet_b64 or ""))
        audit_repo.log_event(
            owner_id, "job.completed", "job", job_id,
            workspace_id=workspace_id, metadata={"filename": filename, "save_mode": save_mode},
        )
        logger.info("job_completed", job_id=job_id, share_token=share_token, duration_ms=duration_ms)

    except Exception as e:
        if reserved_credit:
            billing_repo.refund_job_credit(owner_id, job_id, "refund_job_error")
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        record_job_event("failed", duration_ms=duration_ms)
        logger.error("job_failed", job_id=job_id, error=str(e), duration_ms=duration_ms)
        update_job_status(job_id, "error", error_msg="Analysis failed. Please check the file and try again.")

    finally:
        del df, column_info, outliers, anomaly_data, clustering, context, charts, df_parquet_b64, report_data
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass
        gc.collect()
        if slot_held:
            _release_job_slot()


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

    # Anomaly summary (counts only — never embed raw anomaly rows inside shared markdown)
    if anomaly_data and anomaly_data.get("anomaly_count", 0) > 0:
        md += "---\n\n## 🚨 Anomalies Summary\n\n"
        count = anomaly_data["anomaly_count"]
        pct   = anomaly_data.get("anomaly_pct", 0)
        md += (
            f"Isolation Forest flagged **{count}** anomalies "
            f"(**{pct}%** of rows). Raw anomaly rows are omitted from shared narrative markdown "
            "to keep public links aggregate-only.\n\n"
        )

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

    # Methodology & Limitations
    md += "---\n\n## 🔬 Methodology & Limitations\n\n"
    llm_cfg = get_llm_config()
    md += (
        "| Step | Method | Notes |\n"
        "|------|--------|-------|\n"
        "| Statistical analysis | Polars native aggregation | Mean, median, std, quartiles, skewness |\n"
        "| Outlier detection | IQR method (1.5× fence) | Applied per numeric column |\n"
        "| Anomaly detection | Isolation Forest | contamination auto-tuned, max 5,000 rows sampled |\n"
        "| Clustering | KMeans with elbow method | k=2–6 auto-selected, max 5,000 rows |\n"
        f"| AI narrative | `{llm_cfg['primary_model']}` ({llm_cfg['backend']}) | Aggregate stats only; raw rows not sent to AI |\n\n"
        "> **Limitations:** AI findings should be verified independently. "
        "Analysis is based on statistical summaries — not all patterns may be detected. "
        "Dataset was truncated to 100,000 rows if larger. "
        "Anomaly detection requires at least 2 numeric columns.\n"
    )

    return md
