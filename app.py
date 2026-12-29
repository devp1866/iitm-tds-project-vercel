"""
app.py — Autolysis v2
Flask application: route definitions only.
All business logic lives in services/ and jobs/.
"""

import os
import hmac
import json
import re
import uuid
import time
import secrets
import tempfile
import structlog
from flask import Flask, render_template, request, jsonify, abort, send_from_directory, Response, stream_with_context, g, session
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.middleware.proxy_fix import ProxyFix
from dotenv import load_dotenv

load_dotenv()

from datetime import datetime, timedelta, timezone
from flask import send_file
from jobs.job_queue import submit_job, JobCapacityError
from models.db import get_job, get_report_by_job, get_report_by_token, cancel_job, count_workspace_reports
from services.llm import (
    chat_with_data,
    chat_with_data_stream,
    analyze_column,
    build_safe_llm_payload,
    get_llm_config,
    generate_sql_query,
)
from services.sql_validator import validate_readonly_sql
from services.email_service import send_contact_email
from services.visualizations import generate_column_charts
from services.analysis import (
    read_dataset,
    get_column_info,
    json_serializer,
    sanitize_csv_frame,
    list_excel_sheets,
    preview_excel_sheet,
)
from services.cleaning import parse_cleaning_recipe
from services.messy_preflight import parse_preflight_fixes
from services.recipe_export import generate_recipe
from services.badge import build_receipt_data, render_verified_badge_svg
from services.storage import storage_repo
from models.repositories import (
    PLAN_LIMITS,
    ROLE_RANK,
    WORKSPACE_REPORT_CAPS,
    authorize_report_access,
    billing_repo,
    effective_workspace_retention_days,
    usage_repo,
    workspaces_repo,
)
from services.billing.base import billing_enabled
from services.agent import agent_chat
from services.auth import require_auth, auth_required, allow_guest_demo, current_user, get_or_create_guest_uid, grant_guest_demo_job
from services.metrics import record_request, record_job_event, get_metrics_snapshot
from services.api_v1 import api_v1_bp

logger = structlog.get_logger()


def _init_sentry() -> None:
    """Initialize Sentry error monitoring when SENTRY_DSN and sentry-sdk are available."""
    dsn = os.getenv("SENTRY_DSN", "").strip()
    if not dsn:
        return
    try:
        import importlib

        sentry_sdk = importlib.import_module("sentry_sdk")
        sentry_sdk.init(dsn=dsn, send_default_pii=False, traces_sample_rate=0.1)
        logger.info("sentry_initialized")
    except Exception as exc:
        logger.warning("sentry_init_skipped", error=str(exc)[:120])


_init_sentry()
_startup_llm_cfg = get_llm_config()
logger.info(
    "llm_config",
    llm_backend=_startup_llm_cfg["backend"],
    llm_model=_startup_llm_cfg["primary_model"],
    paid_zero_training_tier=_startup_llm_cfg["paid_zero_training_tier"],
    ai_tier_label=_startup_llm_cfg["ai_tier_label"],
)

# ─────────────────────────────────────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────────────────────────────────────

# CRITICAL for Vercel/serverless: resolve paths relative to THIS FILE,
# not os.getcwd() — which points to a wrong internal directory on Vercel.
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    static_folder=os.path.join(ROOT_DIR, "static"),
    template_folder=os.path.join(ROOT_DIR, "templates"),
)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
_secret_key = (os.getenv("SECRET_KEY") or "").strip()
_WEAK_SECRETS = {"", "dev-secret-key-change-in-prod", "your-secret-key-change-in-production"}
if auth_required() and (_secret_key in _WEAK_SECRETS or len(_secret_key) < 16):
    raise RuntimeError("SECRET_KEY must be set to a strong random value (>=16 chars) when REQUIRE_AUTH=true.")
if not _secret_key:
    _secret_key = "dev-secret-key-change-in-prod"
    logger.warning("insecure_secret_key_configured", hint="Set a strong random SECRET_KEY (>=32 chars) in production.")
app.secret_key = _secret_key
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("COOKIE_SECURE", "false").lower() == "true",
)
app.config["UPLOAD_FOLDER"] = (os.getenv("UPLOAD_FOLDER") or "").strip() or tempfile.gettempdir()
app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_FILE_SIZE_MB", 50)) * 1024 * 1024

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
app.register_blueprint(api_v1_bp)


@app.before_request
def start_request_context():
    g.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    traceparent = request.headers.get("traceparent", "")
    parts = traceparent.split("-") if traceparent else []
    g.trace_id = parts[1] if len(parts) >= 2 and len(parts[1]) == 32 else uuid.uuid4().hex
    g.request_started_at = time.perf_counter()

    # Enforce API key scopes strictly on non-/api/v1/ endpoints (H3).
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer auto_") and not request.path.startswith("/api/v1/"):
        user = current_user()
        if not user or user.get("auth_type") != "api_key":
            return jsonify({"error": "Invalid or revoked API key."}), 401
        scopes = set(user.get("scopes") or [])
        path = request.path
        required = None
        if path == "/submit" or (path.startswith("/job/") and request.method == "DELETE"):
            required = "write:jobs"
        elif path.startswith(("/status/", "/result/", "/export/", "/api/payload/", "/chat", "/column-analyze")):
            required = "read:reports"
        else:
            return jsonify({"error": "API keys are restricted to documented API routes."}), 403
        if required not in scopes and "admin:workspaces" not in scopes:
            return jsonify({"error": f"Insufficient API key scope (requires {required})."}), 403

        # Enforce workspace binding for workspace-scoped API keys on non-/api/v1/ routes.
        bound_ws = user.get("workspace_id")
        if bound_ws:
            if path == "/submit":
                req_ws = (request.form.get("workspace_id") or "").strip()
                if not req_ws or req_ws != bound_ws:
                    return jsonify({"error": "Workspace-bound API key can only submit jobs for its bound workspace."}), 403
            else:
                target_job_id = None
                if path.startswith(("/status/", "/result/", "/api/payload/", "/job/")):
                    parts = [p for p in path.split("/") if p]
                    target_job_id = parts[-1] if parts else None
                elif path.startswith("/export/"):
                    parts = [p for p in path.split("/") if p]
                    target_job_id = parts[-1] if parts else None
                elif path.startswith(("/chat", "/column-analyze")):
                    body_json = request.get_json(silent=True)
                    if isinstance(body_json, dict):
                        target_job_id = str(body_json.get("job_id") or "").strip() or None
                if not target_job_id:
                    return jsonify({"error": "Workspace-bound API key requires a matching workspace job_id."}), 403
                rec = get_job(target_job_id) or get_report_by_job(target_job_id)
                if not rec or rec.get("workspace_id") != bound_ws:
                    return jsonify({"error": "API key is bound to a different workspace and cannot access this job."}), 403


@app.after_request
def add_request_metadata(response):
    request_id = getattr(g, "request_id", "")
    trace_id = getattr(g, "trace_id", "")
    if request_id:
        response.headers["X-Request-ID"] = request_id
    if trace_id:
        response.headers["X-Trace-ID"] = trace_id
    started = getattr(g, "request_started_at", None)
    if started is not None:
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        record_request(response.status_code, duration_ms)
        log_fn = (
            logger.debug
            if (
                request.method == "GET"
                and response.status_code == 200
                and (request.path.startswith("/status/") or request.path == "/health")
            )
            else logger.info
        )
        log_fn(
            "request_complete",
            request_id=request_id,
            trace_id=trace_id,
            method=request.method,
            path=request.path,
            status=response.status_code,
            duration_ms=duration_ms,
        )
    return response


def _compute_static_version() -> str:
    """Compute a deterministic cache-busting tag from static asset mtimes once at boot."""
    newest = 0
    for sub in ("css", "js"):
        folder = os.path.join(ROOT_DIR, "static", sub)
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            try:
                newest = max(newest, int(os.path.getmtime(os.path.join(folder, name))))
            except OSError:
                pass
    return str(newest or "1")


STATIC_ASSET_VERSION = _compute_static_version()


@app.context_processor
def inject_client_config():
    """Expose only Firebase's public web configuration and non-secret app metadata."""
    llm_cfg = get_llm_config()
    return {
        "firebase_web_config": {
            "apiKey": os.getenv("FIREBASE_WEB_API_KEY", ""),
            "authDomain": os.getenv("FIREBASE_WEB_AUTH_DOMAIN", ""),
            "projectId": os.getenv("FIREBASE_WEB_PROJECT_ID", ""),
            "appId": os.getenv("FIREBASE_WEB_APP_ID", ""),
        },
        "require_auth": auth_required(),
        "allow_guest_demo": allow_guest_demo(),
        "agent_mode_enabled": os.getenv("ENABLE_AGENT_MODE", "false").lower() == "true",
        "report_sharing_enabled": os.getenv("REPORT_SHARING_ENABLED", "false").lower() == "true",
        "config_require_verified_email": os.getenv("REQUIRE_VERIFIED_EMAIL", "true").lower() == "true",
        "gemini_primary_model": llm_cfg["primary_model"],
        "llm_backend": llm_cfg["backend"],
        "paid_zero_training_tier": llm_cfg["paid_zero_training_tier"],
        "ai_tier_label": llm_cfg["ai_tier_label"],
        "csrf_token": session.setdefault("csrf_token", secrets.token_urlsafe(32)),
        "site_url": os.getenv("SITE_URL", "https://autolysis.onrender.com"),
        "asset_version": STATIC_ASSET_VERSION,
    }


@app.after_request
def add_security_headers(response):
    """Set safe browser defaults for every response."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("X-Permitted-Cross-Domain-Policies", "none")
    rzp_on = os.getenv("BILLING_ENABLED", "false").strip().lower() == "true"
    script_src = "'self' 'unsafe-inline' 'wasm-unsafe-eval' https://www.gstatic.com https://cdn.plot.ly https://cdnjs.cloudflare.com https://cdn.jsdelivr.net"
    frame_src = "'self'"
    connect_src = "'self' https://cdn.jsdelivr.net https://*.googleapis.com https://*.firebaseio.com https://securetoken.googleapis.com https://identitytoolkit.googleapis.com"
    img_src = "'self' data: blob:"
    if rzp_on:
        script_src += " https://checkout.razorpay.com https://cdn.razorpay.com"
        frame_src += " https://api.razorpay.com https://checkout.razorpay.com"
        connect_src += " https://api.razorpay.com https://lumberjack.razorpay.com"
        img_src += " https://*.razorpay.com"
    response.headers.setdefault(
        "Content-Security-Policy",
        f"default-src 'self'; "
        f"script-src {script_src}; "
        f"frame-src {frame_src}; "
        f"worker-src 'self' blob:; "
        f"style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        f"font-src 'self' https://fonts.gstatic.com; "
        f"img-src {img_src}; "
        f"connect-src {connect_src}; "
        f"frame-ancestors 'self'; base-uri 'self'; form-action 'self'; object-src 'none'",
    )
    if request.is_secure:
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response

# Flask-Limiter needs a Redis TCP URI (redis:// or rediss://). The REST URL
# used by the LLM cache cannot be used as a limiter backend.
_redis_uri = os.getenv("UPSTASH_REDIS_TCP_URL") or os.getenv("UPSTASH_REDIS_URL", "")
if not _redis_uri.startswith(("redis://", "rediss://")):
    _redis_uri = ""
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["200 per day", "60 per hour"],
    storage_uri=_redis_uri if _redis_uri else "memory://",
    in_memory_fallback_enabled=True,
    swallow_errors=True,
)


@limiter.request_filter
def _exempt_infra_and_static():
    """Never rate-limit platform health checks, static assets, crawlers, or HMAC webhooks."""
    if request.path == "/api/v1/webhooks/razorpay" or (
        request.path.startswith("/api/v1/schedules/") and request.path.endswith("/trigger")
    ):
        return True
    return request.endpoint == "static" or request.path in {
        "/health",
        "/metrics",
        "/robots.txt",
        "/sitemap.xml",
        "/favicon.ico",
        "/favicon.png",
    }

ALLOWED_EXTENSIONS = {"csv", "tsv", "json", "parquet", "xlsx"}
MAX_CHAT_MESSAGES = 20
MAX_CHAT_MESSAGE_CHARS = 4_000


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _get_ext(filename: str) -> str:
    return filename.rsplit(".", 1)[1].lower() if "." in filename else ""


def _sanitize_display_filename(raw_filename: str, ext: str) -> str:
    """Preserve Unicode filenames safely for UI/reports while stripping path chars."""
    base = os.path.basename(raw_filename.replace("\\", "/")).strip()
    # Remove control characters and path/shell unsafe characters
    clean = re.sub(r"[\x00-\x1f\x7f<>:\"/\\|?*]+", "_", base).strip(". ")
    if not clean or clean.lower() == ext:
        return f"dataset.{ext}"
    if not clean.lower().endswith(f".{ext}"):
        return f"{clean}.{ext}"
    return clean[:180]


def _validate_messages(messages) -> list[dict] | None:
    """Validate and bound chat history before it reaches an LLM prompt."""
    if not isinstance(messages, list) or not messages or len(messages) > MAX_CHAT_MESSAGES:
        return None
    valid = []
    for message in messages:
        if not isinstance(message, dict):
            return None
        role = message.get("role")
        content = message.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            return None
        content = content.strip()
        if not content or len(content) > MAX_CHAT_MESSAGE_CHARS:
            return None
        valid.append({"role": role, "content": content})
    return valid


# ─────────────────────────────────────────────────────────────────────────────
# PAGES
# ─────────────────────────────────────────────────────────────────────────────

def load_public_eval_summary() -> dict | None:
    """Load sanitized public eval benchmark JSON if present (never fabricates metrics)."""
    summary_path = os.path.join(ROOT_DIR, "evals", "results", "latest_public_summary.json")
    if not os.path.exists(summary_path):
        return None
    try:
        with open(summary_path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("public_eval_summary_load_failed", error=str(exc)[:120])
        return None


SEO_USECASES: dict[str, dict] = {
    "local-csv-analyzer": {
        "path": "/local-csv-analyzer",
        "lang": "en",
        "dir": "ltr",
        "title": "Local CSV Analyzer (Zero Raw Rows Uploaded) — Autolysis",
        "description": "Inspect CSV, TSV, and JSON locally in your browser with DuckDB-WASM SQL, deterministic statistics, and zero raw rows sent to AI.",
        "eyebrow": "Zero-Upload Browser SQL",
        "h1": "Analyze CSV files locally with 0 raw rows uploaded",
        "sub": "Preview schemas offline, run read-only DuckDB-WASM SQL right inside your browser, and inspect every aggregate-only AI payload before it leaves the host.",
        "highlights": [
            ("Local DuckDB-WASM engine", "Runs single-threaded SQL queries directly on your device — lazy-loaded (~5.0 MB) only when you opt in."),
            ("Inspectable AI payload", "Audit the exact aggregate-only JSON via GET /api/payload/<job_id> with raw anomaly rows stripped."),
            ("Reproducible exit", "Export deterministic .py, .ipynb, and .sql recipes using zero LLM tokens."),
        ],
        "cta_label": "Open Local Analyzer",
        "cta_href": "/?preset=saas_orders",
        "alt_label": "Try Multi-File Joins",
        "alt_href": "/?open=join",
    },
    "messy-excel-cleaner": {
        "path": "/messy-excel-cleaner",
        "lang": "en",
        "dir": "ltr",
        "title": "Messy Excel & CSV Cleaner (6-Class Preflight) — Autolysis",
        "description": "Auto-detect merged headers, title rows above headers, footer totals, mixed currencies, European decimals, and ambiguous dates before running EDA.",
        "eyebrow": "6-Class Messy Preflight",
        "h1": "Clean messy Excel & CSV files before AI ever touches them",
        "sub": "Stop getting #VALUE! errors or hallucinated totals from banner rows, merged cells, and currency strings. Toggle reversible fixes and export your cleaning JSON recipe.",
        "highlights": [
            ("Title rows & footers", "Detects metadata banners above headers (CSV/TSV/XLSX) plus Total/Grand Total footer rows."),
            ("Currencies & locale decimals", "Parses $, ₹, €, AED strings and 1.234,56 European decimals without corrupting source labels."),
            ("Multi-sheet XLSX joins", "Pick 2–3 sheets or files, auto-detect join keys, and catch duplicate-key fan-out explosions."),
        ],
        "cta_label": "Clean & Analyze a File",
        "cta_href": "/",
        "alt_label": "Compare Pricing",
        "alt_href": "/pricing",
    },
    "arabic-rtl-charts": {
        "path": "/arabic-rtl-charts",
        "lang": "ar",
        "dir": "rtl",
        "title": "تحليل ملفات CSV والرسوم البيانية العربية (RTL) — Autolysis",
        "description": "حلّل جداول البيانات العربية مع واجهة RTL كاملة، رسوم Plotly معكوسة تلقائياً، وتقارير PDF وPPTX متوافقة مع اللغة العربية.",
        "eyebrow": "دعم كامل للغة العربية RTL",
        "h1": "حلّل بياناتك وأنشئ رسوماً وتقارير عربية احترافية",
        "sub": "واجهة عربية كاملة من اليمين إلى اليسار مع عكس تلقائي لمحاور الرسوم البيانية، دعم التواريخ الهجرية كبيانات محفوظة، وتصدير PDF وPPTX وHTML.",
        "highlights": [
            ("رسوم وتقارير RTL أصلية", "محاور ووسائل إيضاح Plotly معكوسة تلقائياً مع عزل الأرقام والرموز البرمجية LTR."),
            ("خصوصية بدون إرسال صفوف خام", "تشغيل استعلامات DuckDB-WASM محلياً داخل المتصفح مع فحص حمولة JSON قبل إرسالها للذكاء الاصطناعي."),
            ("بيانات تجريبية عربية جاهزة", "جرّب ملف مبيعات الخليج (AED والسنوات الهجرية 1446–1447 AH) بنقرة واحدة."),
        ],
        "cta_label": "جرّب البيانات العربية الآن",
        "cta_href": "/?preset=arabic_sales",
        "alt_label": "عرض الأسعار",
        "alt_href": "/pricing",
    },
    "hi-csv-analysis": {
        "path": "/hi/csv-analysis",
        "lang": "hi",
        "dir": "ltr",
        "title": "मुफ़्त CSV और Excel डेटा विश्लेषण (हिंदी + INR) — Autolysis",
        "description": "भारतीय संख्या प्रारूप (hi-IN), INR मुद्रा, वित्त वर्ष (FY2025-26) और 0 कच्ची पंक्तियों के साथ सुरक्षित डेटा विश्लेषण और PPTX/PDF रिपोर्ट।",
        "eyebrow": "हिंदी · INR · FY2025-26",
        "h1": "अपनी CSV और Excel फ़ाइलों का सटीक विश्लेषण हिंदी में करें",
        "sub": "बिना कच्ची पंक्तियाँ AI को भेजे, गंदे स्प्रेडशीट साफ़ करें, हर संख्या सत्यापित करें, और भारतीय नंबर फॉर्मेटिंग (hi-IN) में PDF व PPTX रिपोर्ट बनाएँ।",
        "highlights": [
            ("भारतीय संदर्भ तैयार", "INR बिक्री, FY2025-26 वित्त वर्ष लेबल और hi-IN संख्या समूहन के साथ स्वतः पहचान।"),
            ("ब्राउज़र-स्थानीय SQL सुरक्षा", "DuckDB-WASM के साथ डेटा आपके डिवाइस पर ही रहता है — कोई क्रेडिट बर्न नहीं।"),
            ("किफ़ायती मूल्य", "फ़्री टियर में शुरू करें; एक बार का रिपोर्ट पैक (₹399–₹499 अनुमानित) जल्द उपलब्ध होगा।"),
        ],
        "cta_label": "हिंदी सैंपल डेटा आज़माएँ",
        "cta_href": "/?preset=hindi_retail",
        "alt_label": "मूल्य निर्धारण देखें",
        "alt_href": "/pricing",
    },
    "es-analisis-csv-local": {
        "path": "/es/analisis-csv-local",
        "lang": "es",
        "dir": "ltr",
        "title": "Análisis CSV y Excel Local sin Subir Filas Crudas — Autolysis",
        "description": "Limpia decimales europeos (1.234,56), ejecuta SQL local con DuckDB-WASM y exporta informes PDF, PPTX y notebooks reproducibles.",
        "eyebrow": "SQL Local · Decimales 1.234,56",
        "h1": "Analiza CSV y Excel auditables sin exponer filas crudas",
        "sub": "Detecta encabezados desplazados, monedas mixtas y decimales europeos/LATAM automáticamente, verifica cifras y exporta código Python, SQL y PPTX.",
        "highlights": [
            ("Decimales y monedas mixtas", "Convierte 1.234,56 y cadenas €, USD, BRL sin destruir los datos originales."),
            ("Verificación determinista", "Cada métrica narrativa se contrasta contra estadísticas de Polars antes de mostrarse."),
            ("Sin quemar créditos en errores", "Las consultas fallidas de IA no consumen cuota mensual."),
        ],
        "cta_label": "Abrir Analizador",
        "cta_href": "/?preset=saas_orders",
        "alt_label": "Ver Precios",
        "alt_href": "/pricing",
    },
    "students": {
        "path": "/students",
        "lang": "en",
        "dir": "ltr",
        "title": "Free Automated EDA & Notebook Export for Students — Autolysis",
        "description": "Upload thesis or coursework CSV/XLSX datasets, export reproducible .py/.ipynb/.sql code, chart-embedded PDFs, and verified audit badges.",
        "eyebrow": "Coursework & Thesis Ready",
        "h1": "Ship reproducible EDA reports & notebooks — zero credit burn",
        "sub": "Built out of IIT Madras TDS coursework: explore datasets locally, catch anomalies, verify numbers deterministically, and export clean Jupyter notebooks you can actually defend.",
        "highlights": [
            ("Zero-token code export", "Download clean .py, .ipynb, and .sql scripts reproducing every cleaning step, IQR fence, and model seed."),
            ("Portfolio-ready trust badge", "Share signed /receipt/<token> pages and embeddable SVG badges in your GitHub README."),
            ("No surprise credit drain", "Free local DuckDB-WASM SQL plus 2-hr ephemeral analysis with zero penalty on failed queries."),
        ],
        "cta_label": "Try Sample Dataset",
        "cta_href": "/?preset=saas_orders",
        "alt_label": "View About & Methodology",
        "alt_href": "/about",
    },
}


@app.route("/")
def index():
    return render_template("index.html", eval_summary=load_public_eval_summary())


@app.route("/about")
def about():
    return render_template("about.html", eval_summary=load_public_eval_summary())


@app.route("/local-csv-analyzer")
def seo_local_csv():
    return render_template("landing_usecase.html", page=SEO_USECASES["local-csv-analyzer"])


@app.route("/messy-excel-cleaner")
def seo_messy_excel():
    return render_template("landing_usecase.html", page=SEO_USECASES["messy-excel-cleaner"])


@app.route("/arabic-rtl-charts")
def seo_arabic_rtl():
    return render_template("landing_usecase.html", page=SEO_USECASES["arabic-rtl-charts"])


@app.route("/hi/csv-analysis")
def seo_hindi_csv():
    return render_template("landing_usecase.html", page=SEO_USECASES["hi-csv-analysis"])


@app.route("/es/analisis-csv-local")
def seo_spanish_csv():
    return render_template("landing_usecase.html", page=SEO_USECASES["es-analisis-csv-local"])


@app.route("/students")
def seo_students():
    return render_template("landing_usecase.html", page=SEO_USECASES["students"])


@app.route("/privacy")
def privacy():
    return render_template("privacy.html")


@app.route("/workspace")
def workspace_page():
    """Opt-in persistent workspace console (default `/` stays 2-hr ephemeral)."""
    return render_template("workspace.html")


@app.route("/pricing")
def pricing_page():
    """Transparent anti-credit-burn pricing tiers (checkout gated by BILLING_ENABLED)."""
    from services.billing.base import BILLING_SKUS

    billing_enabled = os.getenv("BILLING_ENABLED", "false").strip().lower() == "true"
    return render_template(
        "pricing.html",
        tiers=PLAN_LIMITS,
        billing_enabled=billing_enabled,
        billing_skus=BILLING_SKUS,
    )


@app.route("/receipt/<share_token>")
def public_receipt(share_token: str):
    """Public signed audit receipt for a shared report."""
    report = get_report_by_token(share_token)
    if not report:
        abort(404)
    receipt = build_receipt_data(report, share_token, os.getenv("SITE_URL", "https://autolysis.onrender.com"))
    return render_template("receipt.html", receipt=receipt)


@app.route("/badge/<share_token>.svg")
@limiter.exempt
def verified_badge_svg(share_token: str):
    """Embeddable XML-escaped SVG badge for shared reports (404 when revoked/missing)."""
    report = get_report_by_token(share_token)
    if not report:
        abort(404)
    receipt = build_receipt_data(report, share_token, os.getenv("SITE_URL", "https://autolysis.onrender.com"))
    svg = render_verified_badge_svg(receipt)
    resp = Response(svg, mimetype="image/svg+xml; charset=utf-8")
    resp.headers["Cache-Control"] = "no-cache, max-age=0, must-revalidate"
    return resp


@app.route("/report/<share_token>")
def public_report(share_token: str):
    """Public share link — read-only view of analysis results."""
    report = get_report_by_token(share_token)
    if not report:
        abort(404)
    return render_template("report.html", share_token=share_token)


@app.route("/health")
@limiter.exempt
def health():
    return jsonify({"status": "ok", "version": "2.0.0"})


@app.route("/metrics")
@limiter.exempt
def metrics_endpoint():
    """Operational telemetry endpoint (no PII or dataset content)."""
    expected_token = os.getenv("METRICS_TOKEN", "").strip()
    if not expected_token:
        if auth_required():
            return jsonify({"error": "Metrics endpoint disabled until METRICS_TOKEN is configured."}), 503
        return jsonify(get_metrics_snapshot())
    auth_header = request.headers.get("Authorization", "")
    if not hmac.compare_digest(auth_header, f"Bearer {expected_token}"):
        return jsonify({"error": "Unauthorized."}), 401
    return jsonify(get_metrics_snapshot())


@app.route("/robots.txt")
@limiter.exempt
def robots_txt():
    """Serve robots.txt using configured SITE_URL."""
    base_url = (os.getenv("SITE_URL") or request.url_root).strip().rstrip("/")
    body = (
        "User-agent: *\n"
        "Allow: /\nAllow: /pricing\nAllow: /about\nAllow: /privacy\nAllow: /report/\n"
        "Allow: /local-csv-analyzer\nAllow: /messy-excel-cleaner\nAllow: /arabic-rtl-charts\n"
        "Allow: /hi/csv-analysis\nAllow: /es/analisis-csv-local\nAllow: /students\n\n"
        "Disallow: /workspace\nDisallow: /receipt/\nDisallow: /badge/\n"
        "Disallow: /submit\nDisallow: /status/\nDisallow: /result/\n"
        "Disallow: /chat\nDisallow: /column-analyze\nDisallow: /contact\n"
        "Disallow: /api/\nDisallow: /health\nDisallow: /metrics\nDisallow: /static/\n\n"
        f"Sitemap: {base_url}/sitemap.xml\n"
    )
    return Response(body, mimetype="text/plain")


@app.route("/sitemap.xml")
@limiter.exempt
def sitemap_xml():
    """Serve sitemap.xml using configured SITE_URL."""
    from xml.sax.saxutils import escape as xml_escape

    base_url = xml_escape((os.getenv("SITE_URL") or request.url_root).strip().rstrip("/"))
    seo_urls = "\n".join(
        f"  <url><loc>{base_url}{xml_escape(cfg['path'])}</loc><changefreq>monthly</changefreq><priority>0.8</priority></url>"
        for cfg in SEO_USECASES.values()
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"  <url><loc>{base_url}/</loc><changefreq>weekly</changefreq><priority>1.0</priority></url>\n"
        f"  <url><loc>{base_url}/pricing</loc><changefreq>monthly</changefreq><priority>0.8</priority></url>\n"
        f"  <url><loc>{base_url}/about</loc><changefreq>monthly</changefreq><priority>0.7</priority></url>\n"
        f"  <url><loc>{base_url}/privacy</loc><changefreq>monthly</changefreq><priority>0.5</priority></url>\n"
        f"{seo_urls}\n"
        "</urlset>\n"
    )
    return Response(xml, mimetype="application/xml")


@app.route("/favicon.ico")
@app.route("/favicon.png")
@limiter.exempt
def favicon():
    """Redirect legacy favicon requests to the SVG favicon."""
    return send_from_directory(app.static_folder, "favicon.svg",
                               mimetype="image/svg+xml")


# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS API
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/preview/xlsx/csv", methods=["POST"])
@limiter.limit("30 per hour")
@require_auth
def preview_xlsx_sheet_csv():
    """Convert one bounded XLSX worksheet to UTF-8 CSV for local DuckDB-WASM multi-sheet joins."""
    import io

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400
    file = request.files["file"]
    if not file or _get_ext(file.filename or "") != "xlsx":
        return jsonify({"error": "Please upload a valid .xlsx file."}), 400

    requested_sheet = (request.form.get("sheet_name") or "").strip() or None
    max_preview_mb = int(os.getenv("MAX_XLSX_PREVIEW_MB", "10"))
    tmp_path = os.path.join(app.config["UPLOAD_FOLDER"], f"join_{uuid.uuid4().hex}.xlsx")
    try:
        file.save(tmp_path)
        size_bytes = os.path.getsize(tmp_path)
        if size_bytes == 0:
            return jsonify({"error": "The uploaded XLSX file is empty."}), 400
        if size_bytes > max_preview_mb * 1024 * 1024:
            return jsonify({
                "error": f"XLSX file exceeds the {max_preview_mb} MB preview limit. Export target sheets to CSV instead."
            }), 413

        sheets = list_excel_sheets(tmp_path)
        if not sheets:
            return jsonify({"error": "Workbook contains no sheets."}), 400
        active_sheet = requested_sheet if requested_sheet in sheets else sheets[0]
        df = read_dataset(tmp_path, file_type="xlsx", sheet_name=active_sheet)
        buf = io.BytesIO()
        df.write_csv(buf)
        safe_sheet = _safe_download_stem(active_sheet, fallback="sheet")
        return Response(
            buf.getvalue(),
            mimetype="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_sheet}.csv"',
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.error("preview_xlsx_csv_failed", error=str(exc)[:160])
        return jsonify({"error": "Failed to convert Excel sheet for joining."}), 500
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.route("/preview/xlsx", methods=["POST"])
@limiter.limit("30 per hour")
@require_auth
def preview_xlsx():
    """Return worksheet names and first 50 rows for client-side XLSX sheet selection."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400
    file = request.files["file"]
    if not file or _get_ext(file.filename or "") != "xlsx":
        return jsonify({"error": "Please upload a valid .xlsx file."}), 400

    requested_sheet = (request.form.get("sheet_name") or "").strip() or None
    max_preview_mb = int(os.getenv("MAX_XLSX_PREVIEW_MB", "10"))
    tmp_path = os.path.join(app.config["UPLOAD_FOLDER"], f"preview_{uuid.uuid4().hex}.xlsx")
    try:
        file.save(tmp_path)
        size_bytes = os.path.getsize(tmp_path)
        if size_bytes == 0:
            return jsonify({"error": "The uploaded XLSX file is empty."}), 400
        if size_bytes > max_preview_mb * 1024 * 1024:
            return jsonify({
                "error": (
                    f"XLSX preview is limited to {max_preview_mb}MB to protect server memory. "
                    "Export the sheet as CSV for instant preview or submit a smaller workbook."
                )
            }), 413
        preview = preview_excel_sheet(tmp_path, sheet_name=requested_sheet, max_rows=50)
        return jsonify(preview)
    except ValueError as e:
        logger.warning("xlsx_preview_rejected", error=str(e))
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.warning("xlsx_preview_failed", error=str(e))
        return jsonify({"error": "Failed to inspect XLSX workbook. Please verify the file is valid."}), 400
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


DEMO_CSV_BYTES = (
    "order_date,region,plan_tier,seats,mrr_usd,churn_risk,support_tickets\n"
    "2026-01-05,North America,Pro,12,480,0.12,1\n"
    "2026-01-08,Europe,Starter,3,87,0.34,2\n"
    "2026-01-12,Asia Pacific,Enterprise,45,2250,0.08,0\n"
    "2026-01-15,North America,Pro,18,720,0.15,1\n"
    "2026-01-19,Latin America,Starter,4,116,0.41,3\n"
    "2026-01-22,Europe,Enterprise,60,3000,0.06,1\n"
    "2026-01-26,North America,Pro,15,,0.18,2\n"
    "2026-02-02,Asia Pacific,Pro,22,880,0.11,1\n"
    "2026-02-05,Europe,Starter,2,58,0.52,4\n"
    "2026-02-09,North America,Enterprise,85,4250,0.04,0\n"
    "2026-02-14,Middle East,Pro,14,560,0.20,2\n"
    "2026-02-18,Europe,Pro,19,760,0.14,1\n"
    "2026-02-21,North America,Starter,5,145,0.29,2\n"
    "2026-02-25,Asia Pacific,Enterprise,50,2500,0.07,1\n"
    "2026-03-01,Latin America,Pro,11,440,,3\n"
    "2026-03-05,North America,Enterprise,240,18500,0.79,14\n"
    "2026-03-09,Europe,Pro,16,640,0.13,1\n"
    "2026-03-14,Asia Pacific,Starter,3,87,0.38,2\n"
    "2026-03-18,North America,Pro,21,840,0.10,0\n"
    "2026-03-22,Europe,Enterprise,55,2750,0.05,1\n"
    "2026-03-27,Middle East,Starter,4,116,0.31,2\n"
    "2026-04-02,North America,Pro,17,680,0.16,1\n"
    "2026-04-06,Asia Pacific,Pro,25,1000,0.09,1\n"
    "2026-04-10,Europe,Starter,2,58,0.47,3\n"
    "2026-04-15,North America,Enterprise,70,3500,0.05,0\n"
).encode("utf-8")


_SAMPLE_PRESETS = {
    "saas_orders": ("sample_saas_orders.csv", None),
    "hindi_retail": ("sample_hindi_retail.csv", os.path.join("static", "samples", "sample_hindi_retail.csv")),
    "arabic_sales": ("sample_arabic_sales.csv", os.path.join("static", "samples", "sample_arabic_sales.csv")),
}


def _load_sample_bytes(preset: str) -> tuple[str, bytes] | None:
    entry = _SAMPLE_PRESETS.get(preset)
    if not entry:
        return None
    filename, rel_path = entry
    if rel_path is None:
        return filename, DEMO_CSV_BYTES
    full_path = os.path.join(ROOT_DIR, rel_path)
    if not os.path.exists(full_path):
        return None
    with open(full_path, "rb") as fh:
        return filename, fh.read()


@app.route("/sample/<preset>", methods=["GET"])
@limiter.exempt
def download_sample_preset(preset: str):
    """Serve one of the allowlisted synthetic regional sample CSVs."""
    loaded = _load_sample_bytes(preset)
    if not loaded:
        abort(404)
    filename, raw_bytes = loaded
    return Response(
        raw_bytes,
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'inline; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.route("/submit/demo", methods=["POST"])
@limiter.limit("20 per hour")
def submit_demo():
    """Analyze one of the bundled canonical demo CSVs (available without sign-in)."""
    user = current_user()
    is_guest = user is None
    if is_guest:
        if not allow_guest_demo():
            return jsonify({"error": "Authentication required. Sign in to run analysis."}), 401
        owner_id = get_or_create_guest_uid()
    else:
        owner_id = user["uid"]

    data = request.get_json(silent=True) or {}
    preset = str(data.get("preset") or request.form.get("preset") or "saas_orders").strip().lower()
    loaded = _load_sample_bytes(preset)
    if not loaded:
        return jsonify({"error": "Unsupported sample preset."}), 400
    sample_filename, sample_bytes = loaded

    raw_clean = data.get("enable_cleaning", request.form.get("enable_cleaning", "false"))
    enable_cleaning = str(raw_clean).lower() == "true"
    raw_recipe = data.get("cleaning_recipe")
    cleaning_recipe = None
    if raw_recipe is not None and raw_recipe != "":
        try:
            cleaning_recipe = parse_cleaning_recipe(raw_recipe)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

    temp_id = str(uuid.uuid4())
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{temp_id}.csv")
    try:
        with open(file_path, "wb") as handle:
            handle.write(sample_bytes)
        submit_kwargs = {"enable_cleaning": enable_cleaning, "owner_id": owner_id}
        if cleaning_recipe is not None:
            submit_kwargs["cleaning_recipe"] = cleaning_recipe
        submitted_job_id = submit_job(
            file_path,
            sample_filename,
            "csv",
            **submit_kwargs,
        )
        if is_guest:
            grant_guest_demo_job(submitted_job_id)
        logger.info("demo_analysis_submitted", job_id=submitted_job_id, guest=is_guest, preset=preset)
        return jsonify({"job_id": submitted_job_id, "demo": True, "preset": preset}), 202
    except JobCapacityError as e:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        return jsonify({"error": str(e), "retry_after": 15}), 429, {"Retry-After": "15"}
    except Exception as e:
        logger.error("demo_submit_failed", error=str(e))
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        return jsonify({"error": "Unable to start demo analysis. Please try again."}), 500


@app.route("/submit", methods=["POST"])
@limiter.limit("10 per hour")
@require_auth
def submit():
    """
    Upload a file and start an async analysis job.
    Returns job_id immediately — client polls /status/<job_id>.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not _allowed_file(file.filename):
        return jsonify({
            "error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400

    ext = _get_ext(file.filename)
    filename = _sanitize_display_filename(file.filename, ext)
    job_id = str(uuid.uuid4())
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{job_id}.{ext}")

    try:
        file.save(file_path)
        if os.path.getsize(file_path) == 0:
            os.remove(file_path)
            return jsonify({"error": f"The uploaded {ext.upper()} file is empty."}), 400
    except Exception as e:
        logger.error("file_save_failed", error=str(e))
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        return jsonify({"error": "Failed to save uploaded file."}), 500

    # Submit async job — pass enable_cleaning, optional sheet_name & cleaning_recipe
    enable_cleaning = request.form.get("enable_cleaning", "false").lower() == "true"
    sheet_name = (request.form.get("sheet_name") or "").strip() or None
    raw_recipe = request.form.get("cleaning_recipe")
    cleaning_recipe = None
    if raw_recipe is not None and raw_recipe.strip() != "":
        try:
            cleaning_recipe = parse_cleaning_recipe(raw_recipe)
        except ValueError as e:
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except OSError:
                    pass
            return jsonify({"error": str(e)}), 400
    raw_preflight = request.form.get("preflight_fixes")
    preflight_fixes = None
    if raw_preflight is not None and raw_preflight.strip() != "":
        try:
            preflight_fixes = parse_preflight_fixes(raw_preflight)
        except ValueError as e:
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except OSError:
                    pass
            return jsonify({"error": str(e)}), 400

    # Opt-in persistent workspace save (defaults strictly to 2-hr ephemeral).
    save_mode = (request.form.get("save_mode") or "ephemeral").strip().lower()
    if save_mode not in {"ephemeral", "workspace"}:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        return jsonify({"error": "Invalid save_mode. Expected 'ephemeral' or 'workspace'."}), 400
    target_ws_id = (request.form.get("workspace_id") or "").strip() or None
    apply_metrics = (request.form.get("apply_metrics") or "true").strip().lower() != "false"
    expires_at_override = None
    if save_mode == "workspace":
        def _cleanup_temp():
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except OSError:
                    pass
        if g.current_user.get("auth_type") == "guest_demo":
            _cleanup_temp()
            return jsonify({"error": "Sign in to save reports to a workspace."}), 403
        if not target_ws_id:
            _cleanup_temp()
            return jsonify({"error": "workspace_id is required when save_mode is 'workspace'."}), 400
        role = workspaces_repo.get_member_role(target_ws_id, g.current_user["uid"])
        if role is None or ROLE_RANK.get(role, 0) < ROLE_RANK["editor"]:
            _cleanup_temp()
            return jsonify({"error": "Requires Editor, Admin, or Owner role to save reports to this workspace."}), 403
        ent_ws = billing_repo.get_entitlement(g.current_user["uid"])
        ws_cap = WORKSPACE_REPORT_CAPS.get(ent_ws["plan_tier"], WORKSPACE_REPORT_CAPS["free"])
        if ws_cap is not None and count_workspace_reports(target_ws_id) >= ws_cap:
            _cleanup_temp()
            return jsonify({"error": f"Workspace saved report limit reached ({ws_cap}). Delete old reports or upgrade."}), 402
        ws_list = workspaces_repo.list_for_user(g.current_user["uid"])
        ws_rec = next((w for w in ws_list if w["id"] == target_ws_id), None)
        ws_days = effective_workspace_retention_days((ws_rec or {}).get("retention_days", 7), ent_ws["plan_tier"])
        expires_at_override = datetime.now(timezone.utc) + timedelta(days=ws_days)
    else:
        target_ws_id = None

    reserved_credit = False
    if billing_enabled():
        ent_res = billing_repo.reserve_job_entitlement(g.current_user["uid"], job_id)
        if not ent_res.get("allowed"):
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except OSError:
                    pass
            return jsonify({
                "error": ent_res.get("error") or "Quota reached. Please upgrade or add a Report Pack Pass.",
                "code": ent_res.get("mode", "quota_exceeded"),
            }), 402
        reserved_credit = bool(ent_res.get("reserved"))
    else:
        logger.debug("billing_dry_run", job_id=job_id, owner_id=g.current_user["uid"])

    try:
        submit_kwargs = {
            "enable_cleaning": enable_cleaning,
            "owner_id": g.current_user["uid"],
            "sheet_name": sheet_name,
        }
        if billing_enabled():
            submit_kwargs["job_id"] = job_id
            submit_kwargs["reserved_credit"] = reserved_credit
        if cleaning_recipe is not None:
            submit_kwargs["cleaning_recipe"] = cleaning_recipe
        if preflight_fixes is not None:
            submit_kwargs["preflight_fixes"] = preflight_fixes
        if save_mode == "workspace" and target_ws_id:
            submit_kwargs["save_mode"] = "workspace"
            submit_kwargs["workspace_id"] = target_ws_id
            submit_kwargs["apply_metrics"] = apply_metrics
            submit_kwargs["expires_at"] = expires_at_override
        submitted_job_id = submit_job(file_path, filename, ext, **submit_kwargs)
        logger.info("analysis_submitted", job_id=submitted_job_id, filename=filename, cleaning=enable_cleaning, save_mode=save_mode)
        return jsonify({
            "job_id": submitted_job_id,
            "save_mode": save_mode,
            "workspace_id": target_ws_id,
        }), 202
    except JobCapacityError as e:
        if reserved_credit:
            billing_repo.refund_job_credit(g.current_user["uid"], job_id, "refund_capacity_error")
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        return jsonify({"error": str(e), "retry_after": 15}), 429, {"Retry-After": "15"}
    except Exception as e:
        if reserved_credit:
            billing_repo.refund_job_credit(g.current_user["uid"], job_id, "refund_submit_error")
        logger.error("job_submit_failed", error=str(e))
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        return jsonify({"error": "Unable to start analysis. Please try again."}), 500


@app.route("/status/<job_id>", methods=["GET"])
@limiter.exempt
@require_auth
def job_status(job_id: str):
    """Poll job status. Returns status, progress (0-100), and label."""
    job, status, err = authorize_report_access(job_id, g.current_user, min_role="viewer", kind="job")
    if status != 200 or not job:
        return jsonify({"error": err}), status

    response = {
        "job_id": job_id,
        "status": job.get("status", "unknown"),
        "progress": job.get("progress", 0),
        "progress_label": job.get("progress_label", ""),
        "error_msg": job.get("error_msg"),
    }
    return jsonify(response)


@app.route("/result/<job_id>", methods=["GET"])
@limiter.exempt
@require_auth
def get_result(job_id: str):
    """
    Fetch complete analysis results once job is done.
    Returns the full report including charts JSON and share token.
    """
    job, status, err = authorize_report_access(job_id, g.current_user, min_role="viewer", kind="job")
    if status != 200 or not job:
        return jsonify({"error": err}), status

    if job.get("status") != "done":
        return jsonify({"error": "Analysis not yet complete.", "status": job.get("status")}), 202

    report, r_status, r_err = authorize_report_access(job_id, g.current_user, min_role="viewer", kind="report")
    if r_status != 200 or not report:
        return jsonify({"error": r_err}), r_status

    # Parse JSON fields
    try:
        charts = json.loads(report.get("charts_json", "[]"))
    except Exception:
        charts = []

    try:
        column_info = json.loads(report.get("column_info", "{}"))
    except Exception:
        column_info = {}

    try:
        anomaly_data = json.loads(report.get("anomaly_data", "{}"))
    except Exception:
        anomaly_data = {}

    try:
        context = json.loads(report.get("summary_context", "{}"))
    except Exception:
        context = {}

    cleaning_report = context.get("cleaning_report") or None
    has_cleaned_csv = bool(
        cleaning_report and (report.get("df_parquet") or report.get("parquet_object_key"))
    )

    try:
        ent = billing_repo.get_entitlement(g.current_user["uid"])
    except Exception as exc:
        logger.warning("entitlement_lookup_fallback_free", error=str(exc)[:120])
        ent = {"plan_tier": "free", "unbranded_exports": False}
    return jsonify({
        "job_id": job_id,
        "filename": report.get("filename", ""),
        "readme": report.get("readme", ""),
        "charts": charts,
        "column_info": column_info,
        "anomaly_data": anomaly_data,
        "cleaning_report": cleaning_report,
        "has_cleaned_csv": has_cleaned_csv,
        "share_token": report.get("share_token", ""),
        "created_at": report.get("created_at", ""),
        "expires_at": report.get("expires_at"),
        "workspace_id": report.get("workspace_id"),
        "metrics_applied": context.get("metrics_applied") or [],
        "plan_tier": ent["plan_tier"],
        "unbranded_exports": bool(ent["unbranded_exports"]),
    })


@app.route("/job/<job_id>", methods=["DELETE"])
@limiter.exempt
@require_auth
def cancel_job_route(job_id: str):
    """Cancel a pending or running job owned by the authenticated user."""
    cancelled = cancel_job(job_id, g.current_user["uid"])
    if cancelled is None:
        return jsonify({"error": "Job not found."}), 404
    if not cancelled:
        return jsonify({"error": "Job is already in a terminal state."}), 409
    if billing_enabled():
        billing_repo.refund_job_credit(g.current_user["uid"], job_id, "refund_job_cancelled")
    record_job_event("cancelled")
    logger.info("job_cancelled", job_id=job_id, user=g.current_user["uid"])
    return jsonify({"status": "cancelled"}), 200


# ─────────────────────────────────────────────────────────────────────────────
# AI CHAT API
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/chat", methods=["POST"])
@limiter.limit("30 per hour")
@require_auth
def chat():
    """
    AI chat endpoint.
    Body: { "job_id": str, "messages": [{"role": "user"|"assistant", "content": str}] }
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body."}), 400

    job_id = data.get("job_id")
    messages = data.get("messages", [])

    if not job_id:
        return jsonify({"error": "job_id is required."}), 400
    messages = _validate_messages(messages)
    if messages is None:
        return jsonify({
            "error": f"messages must contain 1–{MAX_CHAT_MESSAGES} valid messages; each must be at most {MAX_CHAT_MESSAGE_CHARS} characters."
        }), 400

    report, r_status, r_err = authorize_report_access(job_id, g.current_user, min_role="editor", kind="report")
    if r_status != 200 or not report:
        return jsonify({"error": "Analysis report not found. Run analysis first." if r_status == 404 else r_err}), r_status

    try:
        context = json.loads(report.get("summary_context", "{}"))
    except Exception:
        context = {}

    try:
        reply = chat_with_data(context, messages)
        return jsonify({"reply": reply})
    except Exception as e:
        logger.error("chat_failed", error=str(e))
        return jsonify({"error": "Chat failed. Please try again."}), 500


@app.route("/chat/stream", methods=["POST"])
@limiter.limit("30 per hour")
@require_auth
def chat_stream():
    """
    Streaming AI chat via Server-Sent Events (SSE).
    Body: { "job_id": str, "messages": [{"role": "user"|"assistant", "content": str}] }
    Client reads tokens as they arrive — ChatGPT-style.
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body."}), 400

    job_id = data.get("job_id")
    messages = data.get("messages", [])
    messages = _validate_messages(messages)
    if not job_id or messages is None:
        return jsonify({"error": "job_id and a valid messages array are required."}), 400

    report, r_status, r_err = authorize_report_access(job_id, g.current_user, min_role="editor", kind="report")
    if r_status != 200 or not report:
        return jsonify({"error": "Analysis report not found." if r_status == 404 else r_err}), r_status

    try:
        context = json.loads(report.get("summary_context", "{}"))
    except Exception:
        context = {}

    def _generate():
        try:
            for token in chat_with_data_stream(context, messages):
                # SSE format: data: <token>\n\n
                yield f"data: {json.dumps({'token': token})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error("chat_stream_failed", error=str(e))
            yield f"data: {json.dumps({'error': 'Chat failed. Please try again.'})}\n\n"

    return Response(
        stream_with_context(_generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# COLUMN ANALYSIS API
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/column-analyze", methods=["POST"])
@limiter.limit("20 per hour")
@require_auth
def column_analyze():
    """
    Deep-dive analysis for a single column.
    Body: { "job_id": str, "column": str }
    Returns: { "insight": str (markdown), "charts": [...] }
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body."}), 400

    job_id = data.get("job_id")
    column = data.get("column")

    if not job_id or not isinstance(column, str) or not column.strip() or len(column) > 200:
        return jsonify({"error": "job_id and column are required."}), 400

    report, r_status, r_err = authorize_report_access(job_id, g.current_user, min_role="viewer", kind="report")
    if r_status != 200 or not report:
        return jsonify({"error": r_err}), r_status

    try:
        context = json.loads(report.get("summary_context", "{}"))
    except Exception:
        context = {}

    # Validate column exists
    if column not in context.get("columns", []):
        return jsonify({"error": f"Column '{column}' not found in dataset."}), 400

    try:
        insight = analyze_column(context, column)
    except Exception as e:
        logger.error("column_analyze_failed", error=str(e))
        return jsonify({"error": "Column analysis failed."}), 500

    # Return column charts too (requires rebuilding from context — we use summary stats)
    # For column charts we rely on the client-side Plotly data already loaded
    return jsonify({
        "column": column,
        "insight": insight,
    })


# ─────────────────────────────────────────────────────────────────────────────
# REPORT API (for share link)
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/report/<share_token>", methods=["GET"])
def api_report(share_token: str):
    """Return report data by share token (used by report.html)."""
    report = get_report_by_token(share_token)
    if not report:
        return jsonify({"error": "Report not found."}), 404

    try:
        charts = json.loads(report.get("charts_json", "[]"))
    except Exception:
        charts = []

    try:
        column_info = json.loads(report.get("column_info", "{}"))
    except Exception:
        column_info = {}

    try:
        anomaly_data = json.loads(report.get("anomaly_data", "{}"))
    except Exception:
        anomaly_data = {}

    try:
        ctx = json.loads(report.get("summary_context", "{}"))
    except Exception:
        ctx = {}
    if not isinstance(ctx, dict):
        ctx = {}
    shape = ctx.get("shape") if isinstance(ctx.get("shape"), dict) else {}
    exec_mode = str(ctx.get("execution_mode") or "fast").lower()
    raw_applied = ctx.get("metrics_applied") if isinstance(ctx.get("metrics_applied"), list) else []
    # Decision #4: public share links expose KPI labels/units/matched columns only (no internal formula_sql).
    public_metrics = [
        {
            "slug": m.get("slug"),
            "label": m.get("label"),
            "unit": m.get("unit"),
            "matched_columns": m.get("matched_columns") or [],
        }
        for m in raw_applied
        if isinstance(m, dict)
    ]
    summary_meta = {
        "rows_analyzed": shape.get("rows"),
        "top_correlations": (ctx.get("top_correlations") or [])[:3],
        "cleaning_report": ctx.get("cleaning_report"),
        "metrics_applied": public_metrics,
        "zero_raw_rows_sent": exec_mode in {"fast", "local_sql"},
        "recipe_hash": build_receipt_data(report, share_token, os.getenv("SITE_URL", "https://autolysis.onrender.com"))["recipe_hash"],
    }

    return jsonify({
        "filename": report.get("filename", ""),
        "readme": report.get("readme", ""),
        "charts": charts,
        "column_info": column_info,
        "anomaly_data": anomaly_data,
        "summary_meta": summary_meta,
        "created_at": report.get("created_at", ""),
    })


@app.route("/api/payload/<job_id>", methods=["GET"])
@limiter.exempt
@require_auth
def api_llm_payload(job_id: str):
    """Return the exact aggregate-only JSON payload eligible to be sent to Gemini."""
    job, status, err = authorize_report_access(job_id, g.current_user, min_role="viewer", kind="job")
    if status != 200 or not job:
        return jsonify({"error": err}), status
    if job.get("status") != "done":
        return jsonify({"error": "Analysis not yet complete.", "status": job.get("status")}), 202

    report, r_status, r_err = authorize_report_access(job_id, g.current_user, min_role="viewer", kind="report")
    if r_status != 200 or not report:
        return jsonify({"error": r_err}), r_status

    try:
        context = json.loads(report.get("summary_context", "{}"))
    except Exception:
        context = {}

    safe_payload = build_safe_llm_payload(context)
    llm_cfg = get_llm_config()
    response = jsonify({
        "job_id": job_id,
        "llm_backend": llm_cfg["backend"],
        "llm_model": llm_cfg["primary_model"],
        "paid_zero_training_tier": llm_cfg["paid_zero_training_tier"],
        "ai_tier_label": llm_cfg["ai_tier_label"],
        "zdr_policy_url": llm_cfg["zdr_policy_url"],
        "raw_rows_included": 0,
        "payload": safe_payload,
    })
    response.headers["Cache-Control"] = "no-store"
    return response


_SAFE_TABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def _validate_tables_schema(raw_schema) -> list[dict] | None:
    """Validate optional schema-only table descriptors (never accepts raw row values)."""
    if raw_schema is None:
        return None
    if not isinstance(raw_schema, list) or not (1 <= len(raw_schema) <= 5):
        raise ValueError("tables_schema must contain between 1 and 5 tables.")
    validated: list[dict] = []
    for tbl in raw_schema:
        if not isinstance(tbl, dict):
            raise ValueError("Each table entry must be an object.")
        name = tbl.get("name")
        if not isinstance(name, str) or not _SAFE_TABLE_NAME_RE.match(name):
            raise ValueError("Invalid table name in tables_schema.")
        raw_cols = tbl.get("columns")
        if not isinstance(raw_cols, list) or not (1 <= len(raw_cols) <= 200):
            raise ValueError("Each table must specify between 1 and 200 columns.")
        cols = []
        for col in raw_cols:
            if not isinstance(col, dict):
                raise ValueError("Each column entry must be an object.")
            c_name = col.get("name")
            c_type = col.get("type", "VARCHAR")
            if not isinstance(c_name, str) or not c_name.strip() or len(c_name) > 128:
                raise ValueError("Invalid column name in tables_schema.")
            if not isinstance(c_type, str) or len(c_type) > 64:
                raise ValueError("Invalid column type in tables_schema.")
            cols.append({"name": c_name, "type": c_type.strip() or "VARCHAR"})
        validated.append({"name": name, "columns": cols})
    return validated


@app.route("/chat/sql", methods=["POST"])
@limiter.limit("30 per hour")
@require_auth
def chat_sql():
    """Generate a validated read-only DuckDB SQL query from schema + aggregate stats only.

    Execution happens strictly client-side in DuckDB-WASM (0 raw rows leave the browser).
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON body."}), 400

    question = str(data.get("question") or "").strip()
    if not question or len(question) > 1_000:
        return jsonify({"error": "question is required (max 1000 characters)."}), 400

    job_id = data.get("job_id")
    raw_schema = data.get("tables_schema")
    try:
        tables_schema = _validate_tables_schema(raw_schema)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    previous_sql = data.get("previous_sql")
    previous_error = data.get("previous_error")
    if previous_sql is not None and not isinstance(previous_sql, str):
        return jsonify({"error": "previous_sql must be a string."}), 400
    if previous_error is not None and not isinstance(previous_error, str):
        return jsonify({"error": "previous_error must be a string."}), 400

    context = None
    if job_id:
        if not isinstance(job_id, str):
            return jsonify({"error": "Invalid job_id."}), 400
        report, r_status, r_err = authorize_report_access(job_id, g.current_user, min_role="editor", kind="report")
        if r_status != 200 or not report:
            return jsonify({"error": "Analysis report not found. Run analysis first." if r_status == 404 else r_err}), r_status
        try:
            context = json.loads(report.get("summary_context", "{}"))
        except Exception:
            context = {}
    elif not tables_schema:
        return jsonify({"error": "Either job_id or tables_schema is required."}), 400

    try:
        generated = generate_sql_query(
            context=context,
            question=question,
            tables_schema=tables_schema,
            previous_sql=previous_sql,
            previous_error=previous_error,
        )
        safe_sql = validate_readonly_sql(generated["sql"])
    except ValueError as exc:
        logger.warning("sql_generation_rejected", error=str(exc)[:160])
        return jsonify({"error": f"Generated SQL rejected by safety validator: {exc}"}), 400
    except Exception as exc:
        logger.error("sql_generation_failed", error=str(exc)[:160])
        return jsonify({"error": "Could not generate SQL query. Try rephrasing or use Fast mode."}), 500

    # Zero-error-penalty metering: only record AI query on successful validated response
    usage_repo.record_ai_query_outcome(g.current_user["uid"], success=True)

    response = jsonify({
        "sql": safe_sql,
        "explanation": generated.get("explanation", ""),
        "suggested_chart": generated.get("suggested_chart", {"type": "table", "x": None, "y": None}),
        "raw_rows_sent": 0,
    })
    response.headers["Cache-Control"] = "no-store"
    return response


# ─────────────────────────────────────────────────────────────────────────────
# AGENT CHAT API (LangChain DataFrame Agent)
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/chat/agent", methods=["POST"])
@limiter.limit("20 per hour")
@require_auth
def chat_agent():
    """
    LangChain Pandas DataFrame Agent — executes Python code to answer questions.
    Falls back to stats-based chat if no DataFrame is available.
    Body: { "job_id": str, "question": str }
    Returns: { "answer": str (markdown), "mode": "agent"|"stats_fallback" }
    """
    if os.getenv("ENABLE_AGENT_MODE", "false").lower() != "true":
        return jsonify({"error": "Agent mode is not enabled on this server."}), 503
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body."}), 400

    job_id = data.get("job_id")
    question = data.get("question", "").strip()

    if not job_id or not question:
        return jsonify({"error": "job_id and question are required."}), 400

    report, r_status, r_err = authorize_report_access(job_id, g.current_user, min_role="editor", kind="report")
    if r_status != 200 or not report:
        return jsonify({"error": "Analysis report not found. Run analysis first." if r_status == 404 else r_err}), r_status

    try:
        context = json.loads(report.get("summary_context", "{}"))
    except Exception:
        context = {}

    # Try to load the stored Parquet blob for full agent access
    df_parquet_bytes = report.get("df_parquet")   # bytes field stored in Firestore
    if isinstance(df_parquet_bytes, str):
        import base64
        try:
            df_parquet_bytes = base64.b64decode(df_parquet_bytes)
        except Exception:
            df_parquet_bytes = None

    try:
        result = agent_chat(context, question, df_parquet_bytes)
        return jsonify(result)
    except Exception as e:
        logger.error("agent_chat_failed", error=str(e))
        return jsonify({"error": "Agent chat failed. Please try again."}), 500


# ─────────────────────────────────────────────────────────────────────────────
# PDF EXPORT
# ─────────────────────────────────────────────────────────────────────────────

def _safe_download_stem(raw_name: str, fallback: str = "dataset") -> str:
    """Return an ASCII/HTTP-header-safe filename stem without quotes or CRLF."""
    stem = (raw_name or fallback).rsplit(".", 1)[0]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return (cleaned[:120] or fallback)


@app.route("/export/pdf/<job_id>", methods=["GET"])
@limiter.limit("10 per hour")
@require_auth
def export_pdf(job_id: str):
    """
    Generate and return a production-grade PDF analysis report.
    GET /export/pdf/<job_id>
    Returns: application/pdf download
    """
    import io
    job, status, err = authorize_report_access(job_id, g.current_user, min_role="viewer", kind="job")
    if status != 200 or not job:
        return jsonify({"error": err}), status
    if job.get("status") != "done":
        return jsonify({"error": "Analysis not yet complete."}), 202

    report, r_status, r_err = authorize_report_access(job_id, g.current_user, min_role="viewer", kind="report")
    if r_status != 200 or not report:
        return jsonify({"error": r_err}), r_status

    try:
        context = json.loads(report.get("summary_context", "{}"))
    except Exception:
        context = {}

    try:
        from services.pdf_export import generate_pdf
        pdf_bytes = generate_pdf(report, context)
        filename = _safe_download_stem(report.get("filename", "report"), fallback="report")
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"{filename}_analysis.pdf",
        )
    except Exception as e:
        logger.error("pdf_export_failed", error=str(e))
        return jsonify({"error": "PDF generation failed. Please try again."}), 500


@app.route("/export/cleaned/<job_id>", methods=["GET"])
@limiter.limit("20 per hour")
@require_auth
def export_cleaned_csv(job_id: str):
    """
    Download cleaned dataset directly as a formula-sanitized CSV without persistence.
    Only available while the transient job state is active.
    """
    import base64
    import io
    import polars as pl

    job, status, err = authorize_report_access(job_id, g.current_user, min_role="viewer", kind="job")
    if status != 200 or not job:
        return jsonify({"error": err}), status
    if job.get("status") != "done":
        return jsonify({"error": "Analysis not yet complete."}), 202

    report, r_status, r_err = authorize_report_access(job_id, g.current_user, min_role="viewer", kind="report")
    if r_status != 200 or not report:
        return jsonify({"error": r_err}), r_status

    df_parquet_bytes = report.get("df_parquet")
    parquet_object_key = report.get("parquet_object_key")
    if not df_parquet_bytes and parquet_object_key:
        try:
            df_parquet_bytes = storage_repo.get_object(parquet_object_key)
        except Exception as exc:
            logger.warning("cleaned_csv_storage_fetch_failed", job_id=job_id, error=str(exc)[:120])
            df_parquet_bytes = None
    if not df_parquet_bytes:
        return jsonify({"error": "Cleaned dataset download is not available for this job."}), 404

    if isinstance(df_parquet_bytes, str):
        try:
            df_parquet_bytes = base64.b64decode(df_parquet_bytes)
        except Exception:
            return jsonify({"error": "Invalid dataset buffer."}), 500

    try:
        df = pl.read_parquet(io.BytesIO(df_parquet_bytes))
        csv_bytes = sanitize_csv_frame(df)
        base_name = _safe_download_stem(report.get("filename", "dataset"))
        return Response(
            csv_bytes,
            mimetype="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{base_name}_cleaned.csv"',
                "Cache-Control": "no-store",
            },
        )
    except Exception as e:
        logger.error("cleaned_csv_export_failed", error=str(e))
        return jsonify({"error": "Failed to export cleaned CSV."}), 500


@app.route("/export/recipe/<job_id>", methods=["GET"])
@limiter.limit("30 per hour")
@require_auth
def export_recipe(job_id: str):
    """Export deterministic reproducible .py, .ipynb, or .sql recipe (0 LLM tokens)."""
    fmt = (request.args.get("format") or "py").strip().lower()
    if fmt not in {"py", "ipynb", "sql"}:
        return jsonify({"error": "Unsupported recipe format. Allowed: py, ipynb, sql."}), 400

    job, status, err = authorize_report_access(job_id, g.current_user, min_role="viewer", kind="job")
    if status != 200 or not job:
        return jsonify({"error": err}), status
    if job.get("status") != "done":
        return jsonify({"error": "Analysis not yet complete."}), 202

    report, r_status, r_err = authorize_report_access(job_id, g.current_user, min_role="viewer", kind="report")
    if r_status != 200 or not report:
        return jsonify({"error": r_err}), r_status

    try:
        context = json.loads(report.get("summary_context", "{}"))
    except Exception:
        context = {}

    try:
        content, mimetype, ext = generate_recipe(context, fmt)
        base_name = _safe_download_stem(report.get("filename", "dataset"))
        return Response(
            content,
            mimetype=mimetype,
            headers={
                "Content-Disposition": f'attachment; filename="{base_name}_recipe.{ext}"',
                "Cache-Control": "no-store",
            },
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.error("recipe_export_failed", error=str(e))
        return jsonify({"error": "Failed to generate analysis recipe."}), 500


# ─────────────────────────────────────────────────────────────────────────────
# CONTACT
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/contact", methods=["POST"])
@limiter.limit("5 per hour")
def contact():
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip()
    message = request.form.get("message", "").strip()
    csrf_token = request.form.get("csrf_token", "")

    if (
        not csrf_token or not hmac.compare_digest(csrf_token, session.get("csrf_token") or "")
        or
        not name or not email or not message
        or len(name) > 120
        or len(email) > 320
        or len(message) > 5_000
        or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email)
    ):
        return render_template("about.html", error="Please provide a valid name, email, and message.")

    success, msg = send_contact_email(name, email, message)
    if success:
        return render_template("about.html", success=True)
    else:
        return render_template("about.html", error=msg)


# ─────────────────────────────────────────────────────────────────────────────
# ERROR HANDLERS
# ─────────────────────────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    if request.path.startswith(("/api/", "/status/", "/result/", "/chat", "/column-analyze", "/export/", "/job/")):
        return jsonify({"error": "Resource not found."}), 404
    return render_template("index.html"), 404


@app.errorhandler(413)
def file_too_large(e):
    max_mb = app.config.get("MAX_CONTENT_LENGTH", 50 * 1024 * 1024) // (1024 * 1024)
    return jsonify({"error": f"File too large. Maximum size is {max_mb}MB."}), 413


@app.errorhandler(429)
def rate_limited(e):
    return jsonify({"error": "Too many requests. Please slow down."}), 429


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(
        debug=os.getenv("FLASK_DEBUG", "false").lower() == "true",
        port=int(os.getenv("PORT", "5000")),
        threaded=True,
    )
