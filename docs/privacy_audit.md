# Autolysis v2 — Phase 1 Privacy & Zero-Leakage Audit

**Last updated:** 2026-12-29  
**Scope:** Production hosting (Render free tier, 512 MB RAM, Singapore) + Gemini env-swappable tier + transient/optional S3 storage + cookies.

---

## 1. Live Gemini Tier & Contact Audit (Confirmed 2026-12-28)

| Check | Status | Notes |
| :--- | :--- | :--- |
| Live Render `GOOGLE_API_KEY` billing tier | **Free Tier (AI Studio) — confirmed by owner** | Not on a paid-tier project. Under Google's free-tier Gemini API Terms, submitted aggregate summaries/prompts may be used by Google to improve services. `templates/privacy.html` now discloses this explicitly. Do **not** market "zero training" until Paid Tier billing or Vertex AI is enabled. |
| `GEMINI_BACKEND=vertex` / `GEMINI_PAID_TIER=true` readiness | **Implemented (code, env-swap)** | `services.llm.is_paid_zero_training_tier()` drives `templates/privacy.html`, `/receipt/<token>`, `/badge/<token>.svg`, `/api/payload/<job_id>`, and startup logs. Live Render keeps `GEMINI_PAID_TIER=false` until Paid Tier billing or `GEMINI_BACKEND=vertex` (`GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`) is enabled. |
| Monthly Cloud billing alert (`$5–$10`) | **Pending (when upgrading)** | Set a budget alert in Google Cloud Billing before enabling Paid Tier or Vertex AI. |
| Contact address `dev@autolysis.app` | **Removed (unmonitored)** | Owner confirmed mailbox monitoring is unknown. `templates/privacy.html` now routes all privacy/deletion requests to the working `/about#contact` form (Web3Forms). Confirm `WEB3FORMS_KEY` on Render delivers to your active inbox. |

> **Note:** Startup logs emit only `llm_backend`, `llm_model`, `paid_zero_training_tier`, and `ai_tier_label` (never API keys or credential JSON).

---

## 2. Actual Data Flows (Verified Against Source)

| Stage | Where Data Lives | Retention / Deletion |
| :--- | :--- | :--- |
| Guest local CSV/TSV/JSON preview | User's browser only (`PapaParse` / `FileReader`) | **0 bytes uploaded** to server until user signs in and submits. |
| Authenticated upload (`/submit`) | Temporary file in `UPLOAD_FOLDER` (`/tmp` on Render) | Deleted in `_run_analysis_job` `finally` block immediately after analysis finishes (or on validation/capacity error). |
| Optional Redis worker queue (`JOB_QUEUE_MODE=auto\|redis`, disabled by default on 512 MB) | Upstash Redis key `autolysis:phase1:upload:<job_id>` (base64, max `MAX_QUEUED_UPLOAD_MB=10` MB) | Deleted by worker after processing; capped at `TRANSIENT_TTL_SECONDS` (default 7200s / 2 hours). |
| Analysis results (narrative, charts, stats, anomaly summary) | Neon Postgres (when `DATABASE_URL` set), Upstash Redis, or in-memory fallback | Auto-expires after `TRANSIENT_TTL_SECONDS` (default 2 hours). Immediate removal on job cancel/delete. |
| LLM story & column cache | Upstash Redis REST (when `UPSTASH_REDIS_URL` + `UPSTASH_REDIS_TOKEN` set) | 1-hour TTL (story) / 30-minute TTL (column). Keyed by SHA-256 hash of `build_safe_llm_payload(context)`. |
| `df_parquet` (optional cleaned CSV / legacy agent blob) | Base64 in Redis/in-memory transient state (max 650 KB) | **Known gap:** `models/db.py` `save_report()` currently omits `df_parquet` on Neon Postgres inserts (planned for Phase 2 client-side fallback). |

---

## 3. Strict Aggregate-Only LLM Boundary

All Gemini calls (`generate_story`, `_build_system_context` / chat / streaming chat, and `analyze_column`) route exclusively through `services.llm.build_safe_llm_payload(context)`.

- **Allowed keys:** `filename`, `shape` (`rows`, `cols`), `columns`, `dtypes`, `numeric_aggregates`, `cat_aggregates`, `top_correlations`, `segment_comparisons`, `outliers`, `anomaly_summary` (counts/rates/columns/error **only**), `clustering`, `cleaning_report`.
- **Explicitly stripped:** `anomaly_summary.top_anomalies` (up to 5 raw anomaly rows), `anomaly_indices`, `anomaly_scores`, `column_info`, `df_parquet`, and any unknown keys.
- **User verification:** Authenticated users (and guest demo session owners) can inspect the exact allowlisted JSON via `GET /api/payload/<job_id>` (`Cache-Control: no-store`, owner-checked) or the **"What gets sent to AI?"** modal in the results and chat headers.
- **Exception:** If a user manually pastes raw rows into the chat input box, those user-typed messages are sent to Gemini to answer their question.

---

## 4. Cookies & Browser Storage

| Name | Type | Purpose |
| :--- | :--- | :--- |
| Flask session cookie (`HttpOnly`, `SameSite=Lax`, `Secure` in prod) | Session cookie | Stores `csrf_token` (contact form CSRF), `guest_uid` (per-session guest demo isolation), and `demo_jobs` (last 10 demo job IDs allowed for that guest session). |
| `localStorage.autolysis_lang` | Local storage | Remembers selected UI language (`en`, `es`, `hi`, `fr`, `de`, `pt`, `ar`). |
| `sessionStorage.autolysis_result`, `sessionStorage.chat_<job_id>` | Session storage | Caches active analysis view & chat history inside the current browser tab; cleared on sign-out or new session. |

---

## 5. Render 512 MB RAM Safety Posture

- `JOB_QUEUE_MODE=thread` (default in `render.yaml` and `docker-entrypoint.sh`): single OS process avoids duplicating Polars/sklearn memory between Gunicorn and `jobs.worker`.
- `MAX_CONCURRENT_JOBS=1`: rejects concurrent in-process analysis jobs cleanly with HTTP `429` + `Retry-After: 15` instead of OOMing.
- `IsolationForest(n_jobs=1)` and `sklearn.cluster.KMeans(n_init=5)` replace `n_jobs=-1` and `X[:, None] - centroids[None]` full broadcasting.
- `/preview/xlsx` enforces `MAX_XLSX_PREVIEW_MB` (default `10` MB), checks ZIP archive uncompressed size/entry count against decompression bombs, and streams only the first 50 data rows via `openpyxl` `iter_rows(max_row=51)`.
- Explicit cleanup of heavy DataFrames + `gc.collect()` in `_run_analysis_job` `finally`.
- Run `python tests/bench_rss.py` to measure peak RSS on 1 MB, 10 MB, and 45 MB CSVs (target `< 420 MB`).
