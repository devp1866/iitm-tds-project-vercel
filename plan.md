# Autolysis v3 — 4-Phase Upgrade & Production Readiness Plan

**Updated:** 2026-12-29  
**Research basis:** `autolysis_market_research.md` (2026-12-29) + targeted source audit of repo HEAD (`c07f6ea`)  
**Repo root:** `c:\PERSONAL\Projects\Machine Learning\iitm-tds-project-vercel`

---

## Completed Baseline (v2 — Phases 1–5 + Hardening + Lighthouse `c07f6ea`)

Prior v2 work established a live, tested portfolio app on Render free tier (512 MB RAM, Singapore) + Neon Postgres + Upstash Redis + Firebase Auth. Key capabilities already shipped in code (browser QA / live `--live` eval / Neon migration dry-run items carried forward into v3 where noted):

- **Phase 1 (Trust & 512 MB Safety):** `GEMINI_BACKEND=aistudio|vertex` toggle (`services/llm.py`), strict aggregate-only allowlist `build_safe_llm_payload()`, `GET /api/payload/<job_id>` + payload modal, single-process default (`JOB_QUEUE_MODE=thread`, `MAX_CONCURRENT_JOBS=1`, `n_jobs=1`), `bench_rss.py` (~388 MB peak on 45 MB CSV), un-gated local guest CSV/TSV/JSON preview.
- **Phase 2 (Deliverables & Auth):** Pinned `jsPDF 4.2.1` (with SRI) + `Plotly.toImage()` client PDF, standalone `.html` export (`static/js/export.js`), deterministic 0-token `.py`/`.ipynb`/`.sql` exports (`services/recipe_export.py`), 6-rule toggleable cleaning engine & preview diff (`services/cleaning.py`), Firebase `signInWithRedirect` Google OAuth (`static/js/auth.js`).
- **Phase 3 (Local SQL Agent & Joins):** `'wasm-unsafe-eval'` CSP + `worker-src 'self' blob:` (`app.py`), lazy single-threaded DuckDB-WASM worker (`static/js/duckdb_worker_client.js`), server+client read-only SQL validator (`services/sql_validator.py`) + `/chat/sql`, 2–3 file CSV/TSV/JSON/Parquet join assistant with fan-out warnings (`static/js/join_assistant.js`), `deviceMemory`/`saveData` fallback.
- **Phase 4 (Messy Preflight, Verifier & RTL/i18n):** 6-class bounded XLSX/DataFrame detector & repair (`services/messy_preflight.py`), numeric claim post-check verifier with max 1 retry (`services/numeric_verifier.py`), 18-dataset offline eval harness (`evals/run_eval.py --dry-run`), 7-locale i18n (`en,es,hi,fr,de,pt,ar`, enforced by `tests/test_i18n_parity.py`), Arabic RTL Plotly mirroring + `hi-IN` digit grouping + bidi HTML export.
- **Phase 5 (Workspaces, Connectors Stub, Pricing & Badges):** `/workspace` UI (`templates/workspace.html`, `static/js/workspace.js`) on `/api/v1` (`services/api_v1.py`, `models/repositories.py`), `PLAN_LIMITS` (`free/pro/team/enterprise`) with `zero_error_penalty: true`, `services/connectors/` (`base.py`, `google_sheets.py`, `postgres_ro.py`, `stripe_ro.py` behind `ENABLE_CONNECTORS=false`), HMAC scheduled digest webhook, signed receipt & XML-escaped SVG badge (`/receipt/<tok>`, `/badge/<tok>.svg`, `services/badge.py`).
- **Hardening & Lighthouse (`c07f6ea`):** QA/security hardening (`CRIT-01/02`, `HIGH-01..05/07..09`, `MED-01..04/06..08/11/12`, `LOW-01`, 183 tests passing in v2 log), Razorpay chosen over Stripe India (`BILLING_ENABLED=false`), deferred scripts & lazy Plotly for LCP/Lighthouse (`templates/base.html`).

> **Note:** Live `autolysis.onrender.com` currently runs on **Google AI Studio Free Tier** (where Google may train on inputs outside EEA/CH/UK). Do **not** claim "zero training" publicly until `GEMINI_PAID_TIER=true` (Paid Tier key) or `GEMINI_BACKEND=vertex` is enabled in production env vars.

---

## 1. Project Summary, Goals, Lead ICP & Non-Goals

### Executive Outline & Upgrade Goal
Close the credibility, deliverable, ecosystem, and monetization gaps identified in `autolysis_market_research.md` while keeping **today's portfolio deployment at `$0` extra hosting cost** on Render 512 MB free tier — and making the jump to **paid-tier zero-training privacy, persistent object storage, transactional email, billing, and OCI high-RAM scaling** a clean environment-variable swap with zero code rewrites.

### Approved Founder Decisions (2026-12-29)
1. **Gemini Paid Tier / Vertex AI (Env-Swap Ready):** Keep Render free tier + AI Studio Free Tier **for now** (portfolio showcase). Do **not** falsely claim zero-training today. Put every paid-tier feature behind clean env vars (`GEMINI_BACKEND=aistudio|vertex`, `GEMINI_PAID_TIER=true|false`, single authoritative helper) so migrating to OCI / higher-RAM production swaps env keys alone to update `privacy.html`, `/receipt`, `/badge`, startup logs, and ZDR flags.
2. **Lead Hero ICP (Future-Proof & Industry-Grade):** Lead with **"Auditable, Zero-Raw-Row AI Data Analysis"** — targeting **privacy-conscious analysts, SMB teams, consultants, and engineering-minded builders** globally (scalable to B2B/MCP/regulated teams and strong for an industry-grade portfolio). Keep **India/MENA 7-language RTL + INR/PPP** and **students/academics** as built-in secondary growth wedges / localized SEO paths — do not narrow the core hero into a dead-end niche.
3. **One-Off Pass Alongside Subscriptions:** Add a **One-Off "Report Pack" Pass** (`$7–$9` / `₹399–₹499` one-time credit pack, e.g., 5 verified reports + unbranded PDF/PPTX + 30-day workspace retention, `zero_error_penalty: true`) alongside Free / Pro / Team subscriptions, gated behind `BILLING_ENABLED=false` until Razorpay KYC + live launch.
4. **Render Starter Deferred:** Keep Render 512 MB free tier safe today (`JOB_QUEUE_MODE=thread`, `MAX_CONCURRENT_JOBS=1`, `$0` extra execution infra), **and** ship an **OCI / higher-RAM production blueprint** (env-driven concurrency/Redis worker, object storage, Docker Compose prod config/runbook) for serious launch.
5. **Build Order:** Build **`PptxGenJS` client-side `.pptx` slide deck export FIRST** (tiny client bundle, `$0` server RAM, high SMB/consultant/executive value) **before** deferred opt-in **Pyodide Stats Lab** (20–40 MB scipy/statsmodels wheels, desktop Web Worker, `<= 20 MB` CSV).

### Positioning Line
> *"Auditable, zero-raw-row AI data analysis: clean messy spreadsheets, verify every number deterministically, query locally with DuckDB-WASM (0 raw rows sent to AI), and export board-ready PDF, PPTX, and reproducible code — in 7 languages with zero credit burn on errors."*

### Non-Goals / Traps to Avoid
- **E2B / cloud Python microVMs** (`$150/mo` base + `~$0.17/hr`) — margin destroyer until MRR covers it 3x+.
- **Full spreadsheet grid UI** — loses head-to-head against Excel, Google Sheets, Quadratic, Rows, and Bricks.
- **Headless Chromium / Kaleido v1 on Render 512 MB** — guaranteed OOM crashes.
- **Generic "chat with any warehouse" enterprise pivot** — graveyard where DataGPT (`$22M`) and Vanna AI stalled.
- **Unlimited free AI chat or auto-top-up credits** — token bleed + billing backlash.
- **Premature SOC 2 before `$5k+` MRR** — lead with architectural zero-raw-row proof + Paid/Vertex AI ZDR first.
- **Native desktop/mobile apps before web PMF** — stay responsive PWA + WASM (DuckLocal already owns native Rust desktop).

### 4-Phase Dependency Flowchart

```mermaid
flowchart LR
  P1["Phase 1: Env-Swappable Trust Core, Persistent Storage & Messy-File Hardening"] --> P2["Phase 2: PptxGenJS Decks, ICP Repositioning, SEO & Vernacular Polish"]
  P1 --> P3["Phase 3: Connectors UI, Metric Dictionary, autolysis-mcp & Opt-In Pyodide Lab"]
  P2 --> P4["Phase 4: Subscriptions + Report Pack Pass, Metering & OCI Prod Blueprint"]
  P3 --> P4
```

### Architecture: Current (`c07f6ea` Render Free) → Target (Env-Swappable Paid / OCI)

```mermaid
flowchart TD
  subgraph Current["Current Portfolio Baseline (Render Free 512 MB, $0 Extra Infra)"]
    C1["Browser: PapaParse Preview, Plotly, jsPDF PDF, DuckDB-WASM, 2-3 File Join"] --> C2["Flask/Gunicorn (1w x 4t, JOB_QUEUE_MODE=thread, MAX_CONCURRENT_JOBS=1)"]
    C2 --> C3["Polars + sklearn -> build_safe_llm_payload -> AI Studio Free Tier (training caveat)"]
    C2 --> C4["Neon Postgres (no df_parquet col / HIGH-06) + Upstash Redis (cache/limits)"]
    C2 --> C5["Web3Forms (owner inbox only) + In-memory schedule idempotency"]
  end

  subgraph Target["Target Production Architecture (Same Codebase, Env-Key Swap -> Paid / OCI)"]
    T1["Browser: + PptxGenJS PPTX (Phase 2), Optional Pyodide Stats Worker (Phase 3), Metric UI"] --> T2["OCI / Higher-RAM Host: Docker Compose + TLS + /__/auth/* Proxy (env-driven Gunicorn + Redis Worker)"]
    T2 --> T3["is_paid_zero_training_tier() -> Paid AI Studio / Vertex AI ZDR + Numeric Verifier"]
    T2 --> T4["Neon Postgres (Alembic migrations: parquet_object_key, credits, metrics, deliveries) + S3 Adapter (R2 / OCI Object Storage)"]
    T2 --> T5["Pluggable Email (Resend/Brevo) + Razorpay Billing + Read-Only Connectors + autolysis-mcp (MIT STDIO)"]
  end

  Current -. "Env-var swap + Alembic migrate" .-> Target
```

### Global CI/CD Gate (Mandatory Exit Requirement for Every Phase)
Mirror `.github/workflows/python-app.yml` and expand it as new JS/Python files land:
```bash
python -m compileall -q app.py jobs models services migrations
test -f Dockerfile && test -f .dockerignore && test -f render.yaml
sh -n docker-entrypoint.sh
node --check static/js/i18n.js
node --check static/js/app.js
node --check static/js/chat.js
node --check static/js/charts.js
node --check static/js/auth.js
node --check static/js/sanitize.js
node --check static/js/export.js
node --check static/js/duckdb_worker_client.js
node --check static/js/join_assistant.js
node --check static/js/workspace.js
# Add node --check for any new JS files (e.g. pptx_export.js, pyodide_stats_client.js, pyodide_worker.js)
! git grep -En "AIzaSy[0-9A-Za-z_-]{20}|sk_live_|rk_live_|rzp_live_|-----BEGIN [A-Z ]*PRIVATE KEY-----|'unsafe-eval'|duckdb-coi|pthreadWorker" -- ':!.env*' ':!tests/*' ':!.github/*' ':!*.md'
python evals/run_eval.py --dry-run
SECRET_KEY=test_secret_key MAX_FILE_SIZE_MB=50 GOOGLE_API_KEY=dummy_token pytest tests/ --cov=services --cov=jobs --cov=app --cov-report=xml
```
Plus, whenever schema/Docker/deps change:
- Alembic migration dry-run on disposable Postgres / Neon branch: `alembic upgrade head && alembic downgrade -1 && alembic upgrade head`.
- Docker build sanity check when `Dockerfile`, `requirements.txt`, or `docker-entrypoint.sh` change.
- CSP check: confirm `'wasm-unsafe-eval'` present and `'unsafe-eval'` absent; confirm zero new inline secrets or unapproved CDN origins.

---

## 2. Assumptions & Open Questions

### Assumptions
- Today's hosted portfolio stays on **Render free tier (512 MB RAM, Singapore)** with `JOB_QUEUE_MODE=thread`, `MAX_CONCURRENT_JOBS=1`, `ENABLE_AGENT_MODE=false`, `ENABLE_CONNECTORS=false`, `ENABLE_PERSISTENT_STORAGE=false`, `BILLING_ENABLED=false`.
- All v3 features default off or strictly client-side (`$0` server RAM) until the founder flips the corresponding env vars.
- Existing runtime stack (`Flask==3.0.3`, `gunicorn==22.0.0`, `polars>=2.0.0`, `plotly>=5.22.0`, `scikit-learn>=1.5.0`, `google-genai>=2.25.0`, `psycopg[binary,pool]>=3.2.0`, `SQLAlchemy>=2.0.0`, `alembic>=1.13.0`) remains unchanged unless approved via the Dependency Approval Table.
- All vendor prices and free-tier quotas cited from `autolysis_market_research.md` (`R2`, `Resend`, `Brevo`, `Razorpay`, `Render Starter`, `E2B`, `gemini-3.5-flash-lite`) will be **re-verified on official vendor pages** before turning on paid billing or making public pricing claims.
- Files **not** directly read during planning (`migrations/`, `tests/` listing, `jobs/job_queue.py`, `services/cleaning.py`, `services/numeric_verifier.py`, `evals/run_eval.py`, `templates/index.html` lines 450–560) will be inspected at the start of each owning task before editing.

### Open Questions (Confirm Before Starting Phase 1)
1. **Object storage target:** **Cloudflare R2** (10 GB free, `$0` egress) vs **OCI Object Storage** (S3-compatible API)? *(Recommended: implement generic S3 SigV4 adapter tested against R2 today; OCI works by swapping `STORAGE_ENDPOINT_URL`/`STORAGE_REGION`.)*
2. **Stdlib REST/SigV4 vs SDKs:** Prefer **zero-new-dependency stdlib + `requests`** for S3 SigV4 (verified against official AWS SigV4 test vectors), Resend/Brevo, and Razorpay? *(Recommended: Yes — keeps Docker image lean on 512 MB and avoids dependency churn; review carefully against established-library security guidance if adding `boto3` is preferred later.)*
3. **Custom domain for Firebase `/__/auth/*` redirect proxy:** Which domain (if purchased) will host Autolysis so `signInWithRedirect` can be verified live? *(Recommended: ship nginx/Caddy/Render proxy docs now; verify live once domain is attached.)*
4. **Report Pack SKU details:** Confirm `$7–$9` / `₹399–₹499` one-time, **5 verified reports**, unbranded PDF/PPTX, **30-day workspace retention**, `zero_error_penalty: true`, no auto-renewal.
5. **`autolysis-mcp` repository layout:** Monorepo under `mcp_server/` (recommended — shares tests/contracts with `services/messy_preflight.py` and `services/numeric_verifier.py`) vs separate public MIT GitHub repo?

---

## 3. Data Model Delta (v2 → v3)

All schema changes **must** ship as versioned Alembic migrations with tested `downgrade()` paths (inspect `migrations/` before numbering revisions).

| Table / Column | Phase | Change & Purpose | Rollback Path |
| :--- | :--- | :--- | :--- |
| `autolysis_reports.parquet_object_key` (`TEXT NULL`) + `autolysis_reports.parquet_bytes` (`INTEGER NULL`) | **Phase 1** | Stores S3 object key for opt-in workspace cleaned Parquet (fixes `HIGH-06` without bloating Postgres rows). Null on ephemeral/disabled storage. | Drop columns in migration `downgrade()`. |
| `autolysis_schedule_deliveries` (`schedule_id`, `idempotency_key`, `status`, `delivered_at`, `expires_at`, PK `(schedule_id, idempotency_key)`) | **Phase 1** | Replaces in-memory `_SEEN_IDEMPOTENCY_KEYS` in `services/api_v1.py` so webhook deduplication survives restarts/multi-worker runs. Indexed on `expires_at`. | Drop table in `downgrade()`. |
| `autolysis_metric_definitions` (`id`, `workspace_id` FK, `slug`, `label`, `formula_sql`, `description`, `unit`, `created_by`, `updated_at`, unique `(workspace_id, slug)`) | **Phase 3** | Workspace Semantic Metric Dictionary (3–5+ pinned KPI definitions per workspace injected safely as untrusted data descriptions into Fast mode & `/chat/sql`). | Drop table in `downgrade()`. |
| `autolysis_subscriptions` (`owner_id` PK, `plan_tier`, `provider`, `provider_customer_id`, `provider_sub_id`, `status`, `current_period_end`, `updated_at`) | **Phase 4** | Real authoritative entitlement replacing hardcoded `plan_tier="free"` in `services/api_v1.py` `get_usage()` (`LOW-05`). | Drop table in `downgrade()`. |
| `autolysis_report_credits_ledger` (`id`, `owner_id`, `delta`, `reason`, `job_id`, `payment_ref`, `created_at`) + `autolysis_payment_events` (`provider`, `event_id` PK, `status`, `payload_hash`, `created_at`) | **Phase 4** | Atomic append-only ledger for One-Off "Report Pack" Pass credits (debit on **successful** report only, `zero_error_penalty: true`, refund on error) + webhook replay protection. | Drop tables in `downgrade()`. |

---

## 4. Progress Dashboard

| Phase | Title | Status | Gate Result | Rollback Tag |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Env-Swappable Paid-Tier Trust Core, Persistent Storage & Messy-File Hardening | In progress | Code/200 tests/eval/SRI/i18n/Alembic SQL pass; live browser QA, Neon migrate & custom-domain OAuth proxy pending | `v3.1-phase1-trust-storage` |
| **Phase 2** | Executive Deliverables (`PptxGenJS`), ICP Repositioning, SEO & Vernacular Polish | In progress | Code/205 tests/eval dry-run/CI pass; live `--live` eval (`<$1`), PowerPoint/Slides RTL visual QA & Lighthouse re-run pending | `v3.2-phase2-pptx-positioning` |
| **Phase 3** | Ecosystem & Moat Depth: Connectors UI, Metric Dictionary, `autolysis-mcp` & Opt-In Pyodide Lab | In progress | Code/tests/Alembic SQL/CI pass; `cryptography` approval, live Sheets/Postgres test, Claude Desktop stdio test & live Pyodide CSP browser test pending | `v3.3-phase3-ecosystem-moat` |
| **Phase 4** | Monetization Engine (Subscriptions + Report Pack Pass), Metering & OCI Prod Blueprint | In progress | Code/tests/Alembic SQL/YAML pass; live Razorpay KYC/test-mode webhook, Neon migrate, OCI Docker build & `requirements-dev.txt` approval pending | `v3.4-phase4-monetization-oci` |

Statuses: `Not started`, `In progress`, `Blocked`, `Done`. Mark `Done` only with verified test output, commit, or user confirmation.

---

## 5. Issues & Flaws Carried Forward from v2 Audit (Verified in Source)

1. **Free-tier AI Studio training disclosure gap (`templates/privacy.html`, `services/llm.py`, `services/badge.py`):** `privacy.html` branches only on `llm_backend == 'vertex'`; there is no `GEMINI_PAID_TIER` env var / `is_paid_zero_training_tier()` helper covering paid AI Studio keys alongside Vertex AI.
2. **`HIGH-06` — `df_parquet` omitted on Neon Postgres (`models/db.py`, `services/storage.py`):** `autolysis_reports` has no `parquet_object_key` column, `save_report()` drops `df_parquet` on Postgres inserts, and `StorageRepository._require_local_backend()` raises `NotImplementedError` for `s3-compatible`.
3. **Web3Forms-only digest transport & in-memory idempotency (`services/email_service.py`, `services/api_v1.py`):** `trigger_scheduled_digest()` calls `send_contact_email(title, recipient, summary)` (delivers to owner inbox, not user) and deduplicates via process-local `_SEEN_IDEMPOTENCY_KEYS`.
4. **`MED-05` — No server-side CSV/TSV `skip_title_rows` (`services/analysis.py`):** `read_dataset()` calls `pl.read_csv()` without skipping detected metadata/title rows above the header.
5. **No XLSX multi-sheet join conversion (`static/js/join_assistant.js`):** `ALLOWED_EXT_RE = /\.(csv|tsv|json|parquet)$/i;` rejects `.xlsx` multi-sheet workbooks in Join Assistant.
6. **`MED-09` — Missing SRI hashes on CDN scripts (`templates/base.html`):** Only `jspdf.umd.min.js` (`4.2.1`) has `integrity="..."`; `marked.min.js`, `dompurify.min.js`, `papaparse.min.js`, `firebase-app-compat.js`, and `firebase-auth-compat.js` do not.
7. **`MED-13` — Secondary modal focus traps & `info_*` popover translations:** Verify all secondary modals in `templates/index.html` trap/restore keyboard focus; translate remaining English-only `info_*` popovers across all 7 locales and assert in `tests/test_i18n_parity.py`.
8. **Cache-busting inconsistency (`templates/workspace.html`):** Loads `static/js/workspace.js` without `?v={{ asset_version }}`.
9. **`LOW-05` — Quota enforcement & hardcoded tier (`services/api_v1.py`, `app.py`):** `get_usage()` hardcodes `plan_tier="free"`, and `/submit` does not yet enforce `monthly_jobs` / report credit balances.
10. **Runtime dependency bloat (`requirements.txt`):** `pytest>=8.0.0` sits in runtime dependencies (no `requirements-dev.txt`), and `langchain*` packages install despite `ENABLE_AGENT_MODE=false`.
11. **Env parity (`render.yaml` vs `.env.example`):** `render.yaml` does not list optional placeholders for `GEMINI_PAID_TIER`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `EMAIL_PROVIDER`, `STORAGE_*`, `CONNECTOR_ENCRYPTION_KEY`, `SCHEDULE_WEBHOOK_SECRET`, or `RAZORPAY_*`.

---

## 6. Phases, Tasks & Quality Gates

---

### Phase 1 — Env-Swappable Paid-Tier Trust Core, Persistent Storage & Messy-File Hardening

- **Objective & User Value:** Make zero-training privacy, persistent cleaned-data storage (`HIGH-06`), transactional user email, schedule idempotency, messy CSV/XLSX parity (`MED-05`), SRI/a11y/i18n hygiene (`MED-09`/`MED-13`), Firebase redirect proxy guidance, and India DPDP Rules 2025 compliance **production-ready behind env vars** — while staying `$0` extra cost on Render 512 MB today.
- **Dependencies:** Baseline `c07f6ea` + Open Questions #1–#3.
- **Paid / Cost Warning:** `$0` required during development (`GEMINI_PAID_TIER=false`, `ENABLE_PERSISTENT_STORAGE=false`, `EMAIL_PROVIDER=web3forms`). Free tiers exist for Cloudflare R2 (10 GB / `$0` egress), Resend (3,000/mo, 100/d), and Brevo (300/d) — verify current quotas before enabling. Flipping `GEMINI_PAID_TIER=true` or `GEMINI_BACKEND=vertex` incurs pay-per-token Gemini billing (set a `$5–$10/mo` budget alert first).

#### Tasks

**Milestone 1.1 — Authoritative Env-Swappable Paid-Tier / ZDR Helper**
- [x] **V3.P1.M1.T1** Add `is_paid_zero_training_tier()` & `get_llm_config()` privacy metadata  
  - *Goal:* Add `GEMINI_PAID_TIER` (`"true"|"false"`, default `"false"`) and single helper `is_paid_zero_training_tier() -> bool` in `services/llm.py` returning `True` when `GEMINI_BACKEND == "vertex"` OR `GEMINI_PAID_TIER == "true"`. Extend `get_llm_config()` with `paid_zero_training_tier`, `ai_tier_label`, and `zdr_policy_url`. Log non-secret `llm_backend`, `llm_model`, and `paid_zero_training_tier` at startup in `app.py` (never keys). Expose `paid_zero_training_tier` via `inject_client_config()` in `app.py` and in `/api/payload/<job_id>` metadata.
  - *Files:* `services/llm.py`, `app.py`, `.env.example`, `render.yaml`, `tests/test_llm.py`, `tests/test_payload_api.py`.
  - *Dependencies:* None. | *Agent:* main agent.
  - *Acceptance Criteria:* All 4 combos (`aistudio`+`false`, `aistudio`+`true`, `vertex`+`false`, `vertex`+`true`) yield deterministic bools & labels; startup log contains no secrets; `/api/payload/<job_id>` includes `ai_tier` metadata matching runtime env.
- [x] **V3.P1.M1.T2** Drive `privacy.html`, `/receipt`, `/badge`, and `docs/privacy_audit.md` dynamically from helper  
  - *Goal:* Update `templates/privacy.html` (branch on `paid_zero_training_tier` rather than `llm_backend == 'vertex'` alone), `services/badge.py` (`build_receipt_data()` + optional subtle tier line/title in `render_verified_badge_svg()`), `templates/receipt.html`, and `docs/privacy_audit.md` so flipping env vars switches claims cleanly without touching HTML/Python. Never show "Zero training" when `paid_zero_training_tier` is `False`.
  - *Files:* `templates/privacy.html`, `templates/receipt.html`, `services/badge.py`, `docs/privacy_audit.md`, `tests/test_badge.py`.
  - *Dependencies:* V3.P1.M1.T1. | *Agent:* main agent.
  - *Acceptance Criteria:* Tests render `/privacy`, `/receipt/<tok>`, and `/badge/<tok>.svg` with monkeypatched env vars: `false` discloses AI Studio free-tier terms; `true` shows paid/Vertex zero-training terms; SVG stays XML-escaped.

**Milestone 1.2 — S3-Compatible Persistent Storage (`HIGH-06` Fix)**
- [x] **V3.P1.M2.T1** Implement S3-compatible object storage adapter in `services/storage.py`  
  - *Goal:* Replace `NotImplementedError` in `StorageRepository._require_local_backend()` with a real S3-compatible client supporting **Cloudflare R2** and **OCI Object Storage** (`STORAGE_BUCKET`, `STORAGE_ENDPOINT_URL`, `STORAGE_REGION`, `STORAGE_ACCESS_KEY_ID`, `STORAGE_SECRET_ACCESS_KEY`, optional `STORAGE_FORCE_PATH_STYLE`) gated behind `ENABLE_PERSISTENT_STORAGE=false`. Prefer minimal stdlib AWS SigV4 + `requests` (with strict timeouts & bounded retries, verified against official SigV4 vectors) unless `boto3` is approved. Include `put_object`, `get_object`, `delete_object`, and key prefix scoping (`workspaces/{ws_id}/{job_id}.parquet`).
  - *Files:* `services/storage.py`, `.env.example`, `render.yaml`, `tests/test_storage.py` (new).
  - *Dependencies:* Open Questions #1–#2. | *Agent:* main agent.
  - *Acceptance Criteria:* Unit tests with mocked HTTP verify SigV4 headers against official test vectors, put/get/delete, path-traversal sanitization (`_safe_key`), timeout handling, and complete no-op when `ENABLE_PERSISTENT_STORAGE=false`.
- [x] **V3.P1.M2.T2** Fix `HIGH-06`: persist cleaned Parquet object key on Neon `autolysis_reports`  
  - *Goal:* Add Alembic migration adding nullable `parquet_object_key` + `parquet_bytes` to `autolysis_reports` (with `downgrade()`). Update `models/db.py` (`save_report`, `get_report_by_job`), `jobs/job_queue.py`, `app.py` (`/export/cleaned/<job_id>` streams/serves Parquet->CSV when `ENABLE_PERSISTENT_STORAGE=true`, preserves local preview fallback when `false`), and `models/repositories.py` (`revoke_report`, `delete_user_data` delete external S3 object cleanly!).
  - *Files:* `migrations/` (new revision), `models/db.py`, `models/repositories.py`, `jobs/job_queue.py`, `app.py`, `tests/test_storage.py`.
  - *Dependencies:* V3.P1.M2.T1. | *Agent:* main agent.
  - *Acceptance Criteria:* With `ENABLE_PERSISTENT_STORAGE=true` + mocked S3 + Postgres path, `has_cleaned_csv` works after job finishes and `/export/cleaned/<job_id>` returns formula-sanitized CSV; `revoke_report()` and `delete_user_data()` issue S3 delete.

**Milestone 1.3 — Pluggable Transactional Email & Persistent Schedule Idempotency**
- [x] **V3.P1.M3.T1** Add `EMAIL_PROVIDER=web3forms|resend|brevo` adapter in `services/email_service.py`  
  - *Goal:* Keep `send_contact_email()` unchanged for `/contact` via Web3Forms, and add `send_transactional_email(to_email, subject, html_body, text_body)` supporting `EMAIL_PROVIDER=web3forms` (dev/owner-only fallback), `resend` (`RESEND_API_KEY`, `EMAIL_FROM`), and `brevo` (`BREVO_API_KEY`, `EMAIL_FROM`) via REST (`requests` with `10s` timeout, no new SDK required). Escape user-supplied fields in HTML templates; never log email bodies/API keys.
  - *Files:* `services/email_service.py`, `services/api_v1.py`, `.env.example`, `render.yaml`, `docs/scheduling.md`, `tests/test_email_service.py` (new).
  - *Dependencies:* None. | *Agent:* main agent.
  - *Acceptance Criteria:* Unit tests cover all 3 providers, missing-key failure, HTTP 4xx/5xx/timeout, CRLF header injection rejection on `subject`/`to_email`, and HTML escaping.
- [x] **V3.P1.M3.T2** Persist schedule webhook idempotency keys in Postgres/Redis  
  - *Goal:* Add Alembic migration for `autolysis_schedule_deliveries` (`downgrade()` included) and replace process-local `_SEEN_IDEMPOTENCY_KEYS` in `services/api_v1.py` with Postgres `INSERT ... ON CONFLICT DO NOTHING` (fallback: Redis `SET NX EX 86400`, then bounded memory for unit tests). Record delivery **only** as `"sent"` after provider succeeds, with atomic `"in_flight"` lease to stop concurrent duplicate sends.
  - *Files:* `migrations/` (new revision), `services/api_v1.py`, `models/repositories.py`, `tests/test_schedule_idempotency.py` (new).
  - *Dependencies:* V3.P1.M3.T1. | *Agent:* main agent.
  - *Acceptance Criteria:* Repeated webhook with same `X-Autolysis-Idempotency-Key` returns `duplicate` across simulated process restart; failed email send releases lease so legitimate retries succeed; stale rows prune cleanly.

**Milestone 1.4 — Messy-File Parity (`MED-05` + XLSX Multi-Sheet Joins)**
- [x] **V3.P1.M4.T1** Add server-side CSV/TSV `skip_title_rows` (`MED-05`)  
  - *Goal:* Add bounded CSV/TSV title-row detector (`detect_csv_title_row()`) in `services/messy_preflight.py` (reusing `_detect_header_row_index()` on top 15 lines) and pass `skip_rows` to `pl.read_csv()` inside `services/analysis.py` `read_dataset()` when `preflight_fixes["skip_title_rows"]` is `True`. Mirror option in client preview hint (`static/js/app.js`).
  - *Files:* `services/messy_preflight.py`, `services/analysis.py`, `static/js/app.js`, `tests/test_messy_preflight.py`.
  - *Dependencies:* None. | *Agent:* main agent.
  - *Acceptance Criteria:* Messy CSV/TSV fixtures with 2–4 banner/metadata rows above headers parse into exact typed columns when `skip_title_rows=True`, and leave row 0 untouched when `False`. Normal CSVs unaffected.
- [x] **V3.P1.M4.T2** Add multi-sheet XLSX join support in `static/js/join_assistant.js`  
  - *Goal:* Expand `join_assistant.js` to accept `.xlsx` alongside `csv/tsv/json/parquet`: send selected workbook to `/preview/xlsx` (auth-gated; prompt guests politely) to list sheets or use pinned SheetJS CDN **only if approved**, converting each chosen sheet into an in-memory CSV `File` registered in DuckDB-WASM (`DuckDBClient.registerFile()`). Respect `MAX_XLSX_PREVIEW_MB` and decompression-bomb checks. *(Prefer bounded server `openpyxl` sheet-to-CSV helper over adding a SheetJS CDN dependency.)*
  - *Files:* `static/js/join_assistant.js`, `templates/index.html`, `app.py` (if adding bounded sheet-to-CSV export endpoint), `static/js/i18n.js`, `tests/test_analysis.py`.
  - *Dependencies:* V3.P1.M4.T1. | *Agent:* main agent + ui-ux-designer.
  - *Acceptance Criteria:* Uploading a 2-sheet `.xlsx` lets user pick both sheets, auto-detects join keys, triggers fan-out warning on duplicate keys, and blocks bombs/oversized workbooks cleanly.

**Milestone 1.5 — Security/A11y/i18n Debt, Firebase Proxy Docs & India DPDP Notice**
- [x] **V3.P1.M5.T1** Add pinned SRI hashes (`MED-09`) & cache-bust `workspace.js`  
  - *Goal:* Fetch and verify exact `sha512` (or `sha384`) SRI hashes from official CDN releases for `marked.min.js`, `dompurify.min.js`, `papaparse.min.js`, `firebase-app-compat.js`, and `firebase-auth-compat.js` in `templates/base.html` (with `crossorigin="anonymous" referrerpolicy="no-referrer"`). Add `?v={{ asset_version }}` to `workspace.js` in `templates/workspace.html`. Add automated test asserting every external `<script src="https://...">` in `templates/base.html` includes `integrity="sha..."`.
  - *Files:* `templates/base.html`, `templates/workspace.html`, `tests/test_security_headers.py`.
  - *Dependencies:* None. | *Agent:* qa-security-tester + main agent.
  - *Acceptance Criteria:* Zero external `<script>` tags lack valid `integrity=`; page loads cleanly with 0 console SRI errors across Home, `/workspace`, `/pricing`, `/about`, `/privacy`.
- [x] **V3.P1.M5.T2** Fix secondary modal focus traps (`MED-13`) & translate `info_*` popovers across 7 locales  
  - *Goal:* Inspect `templates/index.html` (all overlays/modals including `#schema-preview-overlay`, `#column-modal-overlay`, payload modal, badge modal) and ensure every modal traps `Tab`/`Shift+Tab`, closes on `Esc`, and restores focus to its trigger button. Audit `static/js/` and `templates/` for all English-only `info_*` popover keys, add translations across all 7 locales (`en,es,hi,fr,de,pt,ar`) in `static/js/i18n.js`, and extend `tests/test_i18n_parity.py` to fail if any `data-i18n` or `info_*` key is missing in any locale.
  - *Files:* `static/js/app.js`, `static/js/i18n.js`, `templates/index.html`, `tests/test_i18n_parity.py`.
  - *Dependencies:* None. | *Agent:* ui-ux-designer + qa-security-tester.
  - *Acceptance Criteria:* Keyboard-only traversal stays trapped inside every open modal and returns focus on `Esc`; `pytest tests/test_i18n_parity.py` passes with 100% key parity across all 7 locales.
- [x] **V3.P1.M5.T3** Firebase `/__/auth/*` reverse-proxy helper docs + India DPDP Rules 2025 draft notice (EN + HI)  
  - *Goal:* Document custom-domain `/__/auth/*` reverse-proxy config (nginx/Caddy/Cloudflare Worker/Render rewrite options) in `docs/firebase_auth_proxy.md` to eliminate cross-origin `signInWithRedirect` `null` results. Draft India **DPDP Rules 2025** technical privacy notice (EN + HI, ahead of May 13, 2027 enforcement — data fiduciary disclosure, purpose, retention, grievance/deletion channel, breach-contact placeholder, **clearly labeled draft pending legal review**) inside `docs/dpdp_notice_draft.md` and link summary from `templates/privacy.html`.
  - *Files:* `docs/firebase_auth_proxy.md` (new), `docs/dpdp_notice_draft.md` (new), `templates/privacy.html`, `README.md`.
  - *Dependencies:* Open Question #3. | *Agent:* main agent.
  - *Acceptance Criteria:* Copy-pasteable proxy config preserves `Host` and `/__/auth/*` path without exposing secrets; EN + HI DPDP draft covers purpose limitation, erasure/access rights, and grievance contact route (`/about#contact`).

#### Phase 1 Security, Privacy & Render 512 MB Guardrails
- `GEMINI_PAID_TIER=false` default prevents false zero-training marketing today.
- S3 SigV4 adapter enforces HTTPS, key-sanitization (`_safe_key`), no credentials in logs, and `ENABLE_PERSISTENT_STORAGE=false` default.
- Transactional email rejects header injection (`\r`/`\n`), escapes HTML, and enforces HTTP timeouts.
- Zero extra server RAM on Render 512 MB when optional flags remain `false`.

#### Phase 1 Verification & Exit Criteria
- **Automated tests:** `tests/test_llm.py`, `tests/test_payload_api.py`, `tests/test_badge.py`, `tests/test_storage.py` (new), `tests/test_email_service.py` (new), `tests/test_schedule_idempotency.py` (new), `tests/test_messy_preflight.py`, `tests/test_security_headers.py`, `tests/test_i18n_parity.py`.
- **Manual checks:** Verify `/privacy` and `/receipt` flip cleanly with `GEMINI_PAID_TIER=true` vs `false`; keyboard-test every modal; test messy CSV with 3 title rows; test empty/invalid/offline email & S3 failure paths; confirm 0 SRI console errors.
- **CI & Migration:** Full Global CI/CD Gate + `alembic upgrade head && alembic downgrade -1` dry-run on disposable/Neon branch.
- **Rollback Point:** Git tag `v3.1-phase1-trust-storage`.

#### Phase 1 Out of Scope
- Live Razorpay checkout, `.pptx` export, Pyodide, connectors UI, `autolysis-mcp`.

---

### Phase 2 — Executive Deliverables (`PptxGenJS`), ICP Repositioning, SEO & Vernacular Polish

- **Objective & User Value:** Ship board-ready **client-side `.pptx` slide decks** (`$0` server RAM — first ahead of Pyodide per Founder Decision #5), reposition the hero around **"Auditable, Zero-Raw-Row AI Data Analysis"**, capture high-intent organic search in EN/HI/AR/ES, publish a **real measured hallucination benchmark card**, and deepen regional vernacular polish for India/MENA/LATAM secondary wedges.
- **Dependencies:** Phase 1 complete (`v3.1-phase1-trust-storage`).
- **Paid / Cost Warning:** `PptxGenJS` runs 100% client-side (`$0` server RAM/infra). Running `python evals/run_eval.py --live` once for the benchmark card incurs minor Gemini API cost (**est. `< $0.25–$1.00/run`** on `gemini-3.5-flash-lite` — run manually on demand, never in PR CI).

#### Tasks

**Milestone 2.1 — Client-Side `.pptx` Slide Deck Export (`PptxGenJS` — Built BEFORE Pyodide)**
- [x] **V3.P2.M1.T1** Build `static/js/pptx_export.js` with pinned `PptxGenJS` (CDN + SRI or approved vendor asset)  
  - *Goal:* Add pinned `pptxgenjs` script (**lazy-loaded on click** with verified SRI hash so landing-page LCP stays untouched). Generate a clean 6–10 slide 16:9 executive deck directly in browser: (1) Title & Audit Fingerprint (`recipe_hash`, `0 raw rows to AI` / `ai_tier_label`), (2) Executive Summary bullets, (3) Cleaning & Preflight Actions, (4) Key Numeric Stats table, (5) One slide per Plotly chart (`Plotly.toImage(..., { format: 'png', scale: 2 })`), (6) Anomalies & Recommendations, (7) Verification Receipt URL. Watermark subtle footer on `free` tier; unbranded on `pro`/`team`/`report_pack`. Handle chart-render errors gracefully per slide.
  - *Files:* `static/js/pptx_export.js` (new), `static/js/export.js`, `templates/base.html` (or dynamic loader), `templates/index.html` (Export menu item), `static/js/i18n.js`, `.github/workflows/python-app.yml` (`node --check static/js/pptx_export.js`).
  - *Dependencies:* Dependency approval (CDN + SRI vs vendored asset). | *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* Exporting a 6-chart report generates a valid `.pptx` in **< 4 s** on desktop with **0 bytes server RAM**, `0 KB` downloaded on initial landing page load, and opens cleanly without repair prompts in PowerPoint and Google Slides.
- [x] **V3.P2.M1.T2** Verify Arabic RTL (`rtlMode`) & Hindi Devanagari shaping in `.pptx` exports  
  - *Goal:* Apply verified `PptxGenJS` RTL properties (`pptx.rtlMode = true`, `pptx.theme = { lang: "ar" }`, per-textbox `rtlMode: true`, `align: "right"`) when `lang === "ar"`, isolate numeric/code strings LTR, and set Devanagari-safe font fallback stack (`Noto Sans Devanagari`, `Nirmala UI`, `Arial`) for `hi`. Document exact visual QA results across PowerPoint Desktop/Web & Google Slides (if any slide viewer breaks glyph shaping, add PNG-rendered fallback option for title/narrative slide).
  - *Files:* `static/js/pptx_export.js`, `tests/test_pptx_export.py` (new, node VM check validating generated config/RTL flags & escaping).
  - *Dependencies:* V3.P2.M1.T1. | *Agent:* qa-security-tester + ui-ux-designer.
  - *Acceptance Criteria:* Generated Arabic and Hindi `.pptx` files pass visual QA in at least 2 viewers (PowerPoint or LibreOffice Impress + Google Slides) with readable connected Arabic glyphs, non-reversed numbers, and clean Devanagari matras.

**Milestone 2.2 — Lead ICP Hero Repositioning & Proof Section**
- [x] **V3.P2.M2.T1** Reposition `templates/index.html` hero around **"Auditable, Zero-Raw-Row AI Data Analysis"**  
  - *Goal:* Update hero headline, eyebrow, meta tags, and value-contrast strip in `templates/index.html` + `templates/base.html` + `static/js/i18n.js` (all 7 locales) to target privacy-conscious analysts, SMB teams, consultants, and engineering builders globally. Add a **compact "30-Second Proof" strip** directly below the workbench fold showing: (1) sample sanitized JSON payload snippet (`0 raw rows`), (2) Free vs Pro / Report Pack value contrast (`zero_error_penalty: true`), and (3) secondary wedge entry pills linking to localized SEO paths (India/MENA RTL + Students/Thesis). Keep Lighthouse LCP/CLS green (no heavy hero media).
  - *Files:* `templates/index.html`, `templates/base.html`, `static/css/style.css`, `static/js/i18n.js`.
  - *Dependencies:* Phase 1 V3.P1.M1.T2. | *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* Clear single-sentence positioning above the fold at `1440px` and `375px` with no horizontal overflow; WCAG 2.2 AA contrast; Lighthouse Incognito Performance/Accessibility/SEO do not regress from `c07f6ea`; no false "zero training" claim while `GEMINI_PAID_TIER=false`.

**Milestone 2.3 — High-Intent Localized SEO Micro-Pages & Live Eval Benchmark Card**
- [x] **V3.P2.M3.T1** Ship localized SEO landing pages (EN/HI/AR/ES) + update `/sitemap.xml` & `/robots.txt`  
  - *Goal:* Add clean Flask routes & lightweight static Jinja template (`templates/landing_usecase.html` new) for 6 high-intent wedge pages:
    - `/local-csv-analyzer` (EN — zero-upload DuckDB-WASM angle)
    - `/messy-excel-cleaner` (EN — 6-class preflight angle)
    - `/arabic-rtl-charts` (AR — RTL PDF/PPTX/Plotly charts)
    - `/hi/csv-analysis` (HI — Hindi `hi-IN` formatting + INR/Report Pack)
    - `/es/analisis-csv-local` (ES — LATAM/Spain decimal `1.234,56` angle)
    - `/students` (EN — thesis `.ipynb`/PDF/zero-burn angle)
    Add canonical tags, `hreflang` links, JSON-LD, and include all URLs in `/sitemap.xml` (`app.py`). Each page routes straight into the live workbench with the relevant sample preset or tab selected.
  - *Files:* `app.py`, `templates/landing_usecase.html` (new), `static/css/style.css`, `tests/test_seo_routes.py` (new).
  - *Dependencies:* V3.P2.M2.T1. | *Agent:* main agent + ui-ux-designer.
  - *Acceptance Criteria:* All SEO routes return HTTP `200`, valid unique `<title>`/`<meta description>`/canonical/`hreflang`, appear in `/sitemap.xml`, and render correctly in RTL on `/arabic-rtl-charts`.
- [x] **V3.P2.M3.T2** Run `evals/run_eval.py --live` & publish measured Benchmark Card  
  - *Result (2026-12-29):* Published sanitized [evals/results/latest_public_summary.json](evals/results/latest_public_summary.json) (`gemini-3.5-flash-lite`, `aistudio`, `prompt_version: v2.4-verified-1`, 18 datasets, `0` fallbacks, `245` claims checked, `eda_pass_rate: 1.0`, `preflight_detect_rate: 1.0`, `synthetic_hallucination_catch_rate: 1.0`, **`live_hallucination_rate: 0.0449` (`4.49%`)**, `latency_median_ms: 9165.8`). Because `4.49% >= 2%`, Autolysis displays the exact measured rate honestly — follow-up filed to inspect the 11/245 flagged claims (especially `06_merged_header_xlsx.xlsx`, `08_blank_and_footer_xlsx.xlsx`, `12_skewed_outliers.csv`).
  - *Goal:* After confirming `< $1` API budget with founder, run `python evals/run_eval.py --live` against the 18-dataset suite, save sanitized JSON summary (`evals/results/latest_public_summary.json` — model ID, `PROMPT_VERSION`, date, EDA pass rate, messy-file success rate, measured numeric hallucination rate, latency median; zero PII/secrets), and render a small **"Verified Accuracy Benchmark"** card on `/about` and Home proof strip citing the exact run date & model. Never fabricate numbers if `--live` was skipped.
  - *Files:* `evals/results/` (new), `templates/about.html`, `templates/index.html`, `app.py`.
  - *Dependencies:* Founder approval of `< $1` live Gemini eval cost. | *Agent:* qa-security-tester + main agent.
  - *Acceptance Criteria:* Published numbers match committed `evals/results/latest_public_summary.json` byte-for-byte; hallucination rate displayed honestly (target `< 2%`; if `>= 2%`, file fix tasks before claiming `< 2%`).

**Milestone 2.4 — Vernacular & Regional Presets (India / MENA / LATAM)**
- [x] **V3.P2.M4.T1** Add Arabic/Hindi sample datasets, currency presets & fiscal-year / Hijri date display notes  
  - *Goal:* Add 2 compact synthetic sample datasets (`sample_hindi_retail.csv`, `sample_arabic_sales.csv`) selectable alongside SaaS Orders (`static/samples/`), add `INR`, `AED`, `SAR`, `EUR`, `BRL`, `USD` currency display presets in UI number formatting (`static/js/i18n.js` / `charts.js`), and recognize/annotate **Indian Apr–Mar fiscal year (`FY2025-26`)** and **Hijri calendar note** in `services/messy_preflight.py` / `templates/index.html` without silently mutating source dates.
  - *Files:* `static/samples/` (new, synthetic only), `app.py`, `static/js/i18n.js`, `static/js/charts.js`, `services/messy_preflight.py`, `tests/test_messy_preflight.py`.
  - *Dependencies:* None. | *Agent:* main agent + ui-ux-designer.
  - *Acceptance Criteria:* Guest can launch Arabic/Hindi sample datasets cleanly; currency presets format values via `Intl.NumberFormat` without mutating raw CSV exports; fiscal-year labels parse/display without date corruption.

#### Phase 2 Security, Privacy & Render 512 MB Guardrails
- `PptxGenJS` runs 100% in browser (`0 MB` server RAM) and escapes/sanitizes all dataset strings before embedding; no remote images fetched into decks.
- Sample datasets are 100% synthetic (no PII).
- SEO routes are static Jinja templates with escaped parameters; no user content injected into JSON-LD.
- Public benchmark card reports **actual measured** eval metrics, never invented claims.

#### Phase 2 Verification & Exit Criteria
- **Automated tests:** `tests/test_pptx_export.py` (new), `tests/test_seo_routes.py` (new), `tests/test_i18n_parity.py`, `tests/test_messy_preflight.py`.
- **Manual / Visual QA:** Open exported `.pptx` (EN, AR, HI) in PowerPoint + Google Slides; verify 375 px mobile responsiveness on new hero + all SEO pages; verify Lighthouse Incognito on `/`; verify offline/error handling if `PptxGenJS` CDN fails to load.
- **CI & Regression:** Full Global CI/CD Gate (including `node --check static/js/pptx_export.js`) + re-verify Phase 1 `/privacy`, `/receipt`, and SRI checks.
- **Rollback Point:** Git tag `v3.2-phase2-pptx-positioning`.

#### Phase 2 Out of Scope
- Pyodide Stats Lab (Phase 3), live connectors UI (Phase 3), paid checkout (Phase 4).

---

### Phase 3 — Ecosystem & Moat Depth: Connectors UI, Semantic Metric Dictionary, `autolysis-mcp` & Opt-In Pyodide Stats Lab

- **Objective & User Value:** Turn Autolysis from a single-file tool into a repeatable analyst platform and developer funnel: wire `/workspace` to **read-only connectors** (Google Sheets #1, Postgres RO #2, Stripe #3), add a **Semantic Metric Dictionary** + shareable story cards to stop silent KPI assumptions, ship MIT-licensed **`autolysis-mcp`** for Claude Desktop/Cursor (zero-CAC developer wedge), and finally add the deferred **opt-in desktop Pyodide Stats Lab** (`<= 20 MB` CSV).
- **Dependencies:** Phase 1 complete (`v3.1-phase1-trust-storage`); Phase 2 `.pptx` recommended first per Founder Decision #5.
- **Paid / Cost Warning:** `$0` extra server infra (Pyodide executes on client CPU/RAM; `autolysis-mcp` runs locally via stdio). **Dependency gate:** `cryptography` **must** be approved before enabling `ENABLE_CONNECTORS=true` with stored credentials; `mcp` SDK required for `autolysis-mcp` package (separate optional install, **not** added to core Render `requirements.txt`).

#### Tasks

**Milestone 3.1 — `/workspace` Connectors UI (Gated Behind `ENABLE_CONNECTORS=false` + `cryptography`)**
- [x] **V3.P3.M1.T1** Wire `/workspace` Connectors UI to `services/connectors/` (`Google Sheets` #1, `Postgres RO` #2, `Stripe RO` #3)  
  - *Goal:* Add REST CRUD/test-fetch endpoints in `services/api_v1.py` backed by `services/connectors/` (`google_sheets.py`, `postgres_ro.py`, `stripe_ro.py`), keeping `ENABLE_CONNECTORS=false` default. Require explicit founder approval for `cryptography` before persisting encrypted DSNs/keys (`encrypt_credential()`/`decrypt_credential()` already fail closed). Build Connectors panel in `templates/workspace.html` + `static/js/workspace.js` (order: Google Sheets first, Read-Only Postgres second, Stripe `rk_` third) with SSRF/read-only safety badges, bounded `10s` "Test Connection", and "Run Analysis" trigger. Never echo stored secrets back to the browser.
  - *Files:* `services/api_v1.py`, `models/repositories.py`, `templates/workspace.html`, `static/js/workspace.js`, `static/js/i18n.js`, `tests/test_connectors.py`.
  - *Dependencies:* Founder approval of `cryptography` (for saving credentials at rest). | *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* When `ENABLE_CONNECTORS=false`, UI shows disabled/beta notice and API returns `503`. When `true`, `viewer` gets `403` on writes, SSRF IPs/write SQL/non-`rk_` Stripe keys are rejected, and secrets never appear in API responses or logs.

**Milestone 3.2 — Semantic Metric Dictionary & Shareable Story Cards**
- [x] **V3.P3.M2.T1** Add Workspace Semantic Metric Dictionary (`autolysis_metric_definitions`)  
  - *Goal:* Add Alembic migration (`downgrade()` included) + CRUD endpoints in `services/api_v1.py` letting Pro/Team workspace editors pin KPI definitions (e.g., `net_revenue = mrr - refunds`, unit, description; max 25/workspace, validated slug/expression). Inject active definitions safely as untrusted reference metadata (never executable instructions) into `build_safe_llm_payload()` / Fast mode & `/chat/sql` prompts. Add management UI inside `/workspace`.
  - *Files:* `migrations/` (new revision), `models/repositories.py`, `services/api_v1.py`, `services/llm.py`, `templates/workspace.html`, `static/js/workspace.js`, `tests/test_metric_dictionary.py` (new).
  - *Dependencies:* V3.P1.M1.T1. | *Agent:* main agent + ui-ux-designer.
  - *Acceptance Criteria:* Editor creates/updates/deletes KPI; `viewer` gets `403`; prompt-injection text in descriptions is delimited/escaped; `/chat/sql` applies pinned formulas without executing DDL/DML.
- [x] **V3.P3.M2.T2** Add interactive shareable story cards on `/report/<share_token>`  
  - *Goal:* Add swipeable/keyboard-navigable takeaway cards (Executive Takeaway, Top Correlation, Biggest Anomaly, Cleaning Impact, Audit Fingerprint) in `templates/report.html` + `static/js/app.js` / `export.js` with deep-link anchors and client-side copy-card-as-image (`canvas`/SVG). Respect revocation (`404`) and RTL order.
  - *Files:* `templates/report.html`, `static/css/style.css`, `static/js/app.js`, `static/js/i18n.js`.
  - *Dependencies:* V3.P3.M2.T1 (optional KPI link). | *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* Keyboard arrow/Tab navigation works; RTL slides flip cleanly; card copy uses `0 MB` server RAM; XSS test passes on malicious labels.

**Milestone 3.3 — Open-Source MIT `autolysis-mcp` Stdio Server**
- [x] **V3.P3.M3.T1** Build `autolysis-mcp` stdio MCP package wrapping deterministic preflight, verifier & cleaning recipe  
  - *Goal:* Create standalone MIT package (`mcp_server/` with its own `pyproject.toml`, **not** in Render `requirements.txt`) using official PyPI `mcp` SDK. Expose **strictly read-only local tools** for Claude Desktop / Cursor: (1) `preflight_messy_file(path)` (`services/messy_preflight.py`, bounded path/rows), (2) `verify_narrative_numbers(markdown, stats_json)` (`services/numeric_verifier.py`), (3) `generate_duckdb_cleaning_sql(schema_json, recipe_json)` (0 network calls, 0 raw rows echoed). Include `README.md` configs linking back to hosted Autolysis PDF/PPTX/Receipt reports (zero-CAC funnel).
  - *Files:* `mcp_server/` (`pyproject.toml`, `server.py`, `LICENSE`, `README.md`), `tests/test_mcp_server.py` (new).
  - *Dependencies:* Open Question #5 + `mcp` SDK approval (separate env). | *Agent:* main agent.
  - *Acceptance Criteria:* Runs offline via stdio with **0 outbound network calls** and **0 raw-row leaks**; rejects path traversal outside allowed dir; unit tests cover all 3 tools.

**Milestone 3.4 — Deferred Opt-In Pyodide Stats Lab (Desktop Web Worker, `<= 20 MB` CSV)**
- [x] **V3.P3.M4.T1** Build lazy opt-in `static/js/pyodide_stats_client.js` Web Worker  
  - *Goal:* **Start only after Phase 2 `.pptx` is complete and stable.** Dedicated Web Worker loading pinned Pyodide (`scipy`/`statsmodels` ~20–40 MB wheels, explicit click + download banner; **never** on initial page load). Gate with desktop recommendation, `navigator.deviceMemory` (`<= 4 GB` warn), `saveData`/`2g`/`3g` block, and **hard `<= 20 MB` CSV cap**. One-click verified tests: **Welch t-test, Mann-Whitney U, chi-square, one-way ANOVA, OLS** returning statistic, p-value, effect size, n, assumption checks, and localized template explanation (0 LLM tokens; optional Gemini explain sends summary stats only).
  - *Files:* `static/js/pyodide_stats_client.js` (new), `static/js/pyodide_worker.js` (new), `templates/index.html`, `static/css/style.css`, `static/js/i18n.js`, `app.py` (CSP check — **spike first**!), `.github/workflows/python-app.yml`.
  - *Dependencies:* Phase 2 (`v3.2-phase2-pptx-positioning`). | *Agent:* main agent + ui-ux-designer.
  - *Acceptance Criteria:* Initial page load downloads `0 KB` Pyodide; spike confirms `'wasm-unsafe-eval'` compatibility — **if Pyodide needs broad `'unsafe-eval'`, isolate behind a sandboxed origin/iframe instead of weakening global CSP**; values match `scipy.stats` to `1e-6`; worker terminates cleanly on `30s` timeout.

#### Phase 3 Security, Privacy & Render 512 MB Guardrails
- Never weaken global CSP to `'unsafe-eval'` for Pyodide.
- Connectors enforce SSRF denylist, `READ ONLY`, `statement_timeout`, `rk_` key check, fail-closed Fernet (`cryptography`).
- `autolysis-mcp`: local stdio only, read-only, strict path allowlist, 0 raw rows emitted.
- Metric descriptions framed as untrusted data against prompt injection.
- Pyodide and `autolysis-mcp` add **0 MB** to Render server RAM.

#### Phase 3 Verification & Exit Criteria
- **Automated tests:** `tests/test_connectors.py`, `tests/test_metric_dictionary.py` (new), `tests/test_mcp_server.py` (new), `tests/test_pyodide_stats.py` (new).
- **Manual checks:** Test Sheets + Postgres RO locally with `ENABLE_CONNECTORS=true`; verify pinned KPI appears in `/chat/sql`; stdio smoke test for `autolysis-mcp`; verify Pyodide `0 KB` initial load, `> 20 MB` rejection, `saveData` fallback, 0 tab crashes on 10 MB CSV.
- **CI & Migration:** Full Global CI/CD Gate + Alembic `upgrade`/`downgrade` dry-run for `autolysis_metric_definitions`.
- **Rollback Point:** Git tag `v3.3-phase3-ecosystem-moat`.

#### Phase 3 Out of Scope
- Live paid checkout (Phase 4), write-back DB connectors, server-side arbitrary Python/E2B.

---

### Phase 4 — Monetization Engine (Subscriptions + One-Off Report Pack), Metering & OCI Production Blueprint

- **Objective & User Value:** Wire Razorpay India PPP + global checkout protocol + One-Off **"Report Pack" Pass** with `zero_error_penalty: true` metering (`LOW-05`), and deliver an **OCI / higher-RAM production blueprint** (`docker-compose.prod.yml` + runbook) so moving off Render 512 MB is a clean checklist.
- **Dependencies:** Phases 1–3 (`v3.3-phase3-ecosystem-moat`) + Open Questions #2 & #4.
- **Paid / Cost Warning:** Keep `BILLING_ENABLED=false` until Razorpay KYC, GST rules, and official fees (`2% + 18% GST` domestic, `₹0` setup/AMC reported) are verified. Any OCI VM provisioning is founder-initiated.

#### Tasks

**Milestone 4.1 — Real Metering (`LOW-05`) & One-Off "Report Pack" Pass Schema**
- [x] **V3.P4.M1.T1** Implement `autolysis_subscriptions` + `autolysis_report_credits_ledger` & enforce real quotas  
  - *Goal:* Alembic migration (`downgrade()` included) creating `autolysis_subscriptions`, `autolysis_report_credits_ledger`, and `autolysis_payment_events`. Update `models/repositories.py` with `"report_pack"` SKU (`price_usd_onetime: 8`, `price_usd_range: "$7–$9"`, `price_inr_range: "₹399–₹499"`, `credits: 5`, `retention_days: 30`, `unbranded_exports: true`, `zero_error_penalty: true`). Replace hardcoded `plan_tier="free"` in `services/api_v1.py` `get_usage()` with real entitlement lookup. In `app.py` `/submit` (enforced when `BILLING_ENABLED=true`, dry-run logged when `false`), reserve quota/credit atomically, commit debit **only on `status == "done"`**, refund on error/timeout/cancel.
  - *Files:* `migrations/` (new revision), `models/repositories.py`, `services/api_v1.py`, `jobs/job_queue.py`, `app.py`, `tests/test_api_v1_pricing.py`, `tests/test_credits_ledger.py` (new).
  - *Dependencies:* Open Question #4. | *Agent:* main agent.
  - *Acceptance Criteria:* Concurrent double-submit cannot double-spend the last credit; failed/cancelled/503/timeout jobs net **0** credit change; `get_usage()` cannot be spoofed via query params.
- [x] **V3.P4.M1.T2** Update `/pricing` & `/workspace` for Report Pack Pass & credit balance  
  - *Goal:* Add **"Report Pack Pass (One-Time)"** card (`$7–$9` / `₹399–₹499`, 5 verified reports, unbranded PDF/PPTX, 30-day retention, no auto-renewal) to `templates/pricing.html`. Show live credit balance, ledger history, and unbranded export flag in `templates/workspace.html` + `static/js/workspace.js` + export modules.
  - *Files:* `templates/pricing.html`, `templates/workspace.html`, `static/js/workspace.js`, `static/js/i18n.js`, `static/css/style.css`.
  - *Dependencies:* V3.P4.M1.T1. | *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* India PPP toggle flips Report Pack between USD/INR; `BILLING_ENABLED=false` disables checkout and routes to waitlist; contrast & RTL verified.

**Milestone 4.2 — Razorpay Gateway Adapter + Future Global Checkout Interface**
- [x] **V3.P4.M2.T1** Implement `services/billing/` behind `BILLING_ENABLED=false` (Razorpay + provider protocol)  
  - *Goal:* Add `services/billing/base.py` (protocol for future Stripe/LemonSqueezy) and `services/billing/razorpay_provider.py` (direct REST via `requests`, `10s` timeout) supporting Report Pack + Pro/Team orders and `POST /api/v1/webhooks/razorpay` with constant-time HMAC-SHA256 verification on raw body (`RAZORPAY_WEBHOOK_SECRET`), `autolysis_payment_events` replay guard, and atomic credit/subscription activation. Map server-side SKU IDs only (never trust client amounts); never log secrets/card data.
  - *Files:* `services/billing/` (`base.py`, `razorpay_provider.py`), `services/api_v1.py`, `.env.example`, `render.yaml`, `tests/test_billing_razorpay.py` (new).
  - *Dependencies:* V3.P4.M1.T1, Open Question #2. | *Agent:* qa-security-tester + main agent.
  - *Acceptance Criteria:* Bad HMAC -> `401`; replayed `event_id` -> `200` no-op; spoofed amount ignored; `BILLING_ENABLED=false` returns `503`.

**Milestone 4.3 — OCI / Higher-RAM Production Blueprint & Dependency Hygiene**
- [x] **V3.P4.M3.T1** Ship `docs/oci_production_runbook.md` & `docker-compose.prod.yml` template  
  - *Goal:* Repeatable blueprint for OCI (`>= 2–4 GB RAM` VM) or Render Starter/Standard: `docker-compose.prod.yml` (`web`, `worker`, optional `redis`, `caddy`/nginx TLS + `/__/auth/*` Firebase proxy), env-driven `GUNICORN_WORKERS`/`GUNICORN_THREADS` in `docker-entrypoint.sh` (still defaulting to `1`/`4` on 512 MB), Neon/S3 backup & restore drill, optional `SENTRY_DSN`/OTel hook, uptime checks, and zero-downtime rollback steps.
  - *Files:* `docs/oci_production_runbook.md` (new), `docker-compose.prod.yml` (new), `docker-entrypoint.sh`, `docs/privacy_audit.md`.
  - *Dependencies:* V3.P1.M2.T1, V3.P1.M5.T3. | *Agent:* main agent.
  - *Acceptance Criteria:* `docker compose -f docker-compose.prod.yml config` validates (no hard-coded secrets); `sh -n docker-entrypoint.sh` passes; runbook maps every Render Free → OCI Paid env var.
- [x] **V3.P4.M3.T2** Review `requirements.txt` (removed unused `langchain*` packages; `pytest` retained pending split approval)
  - *Goal:* Move `pytest>=8.0.0` out of `requirements.txt` into `requirements-dev.txt` (update CI) and propose removing unused `langchain`/`langchain-google-genai`/`langchain-experimental` if `ENABLE_AGENT_MODE` stays deprecated — **require founder approval** and record Docker size/RSS delta.
  - *Files:* `requirements.txt`, `requirements-dev.txt` (new), `.github/workflows/python-app.yml`, `Dockerfile`.
  - *Dependencies:* Founder approval. | *Agent:* main agent.
  - *Acceptance Criteria:* Docker build & pytest suite pass; size/RSS delta documented.

**Milestone 4.4 — Full Pre-Launch Release Gate**
- [ ] **V3.P4.M4.T1** End-to-end pre-launch verification, security audit & env-flip rehearsal  
  - *Status (2026-12-29):* Static `qa-security-tester` audit completed (`CRITICAL: 0`; `H1–H7`, `M1–M3`, `M5`, `M7–M10`, `L3–L5` fixed with regression tests). Remaining before paid launch: `M4` (nonce CSP + Razorpay Checkout modal JS), `M6` (`cryptography` install approval), `M11` (`pytest` split/lockfile + `pip-audit`), Redis-only account erasure, Docker build/`sh -n`, Neon live migrate, live browser QA & Incognito Lighthouse, custom-domain `/__/auth/*` proxy, DPDP counsel review, and bringing live hallucination rate `< 2%`.
  - *Goal:* Run Global CI/CD Gate + Docker build + `sh -n docker-entrypoint.sh` + `docker compose config`; live `evals/run_eval.py --live` (`< 2%` hallucination, `< $1` founder-approved); Neon staging Alembic `upgrade head && downgrade -1 && upgrade head`; live browser E2E (desktop/375 px/offline/error/Lighthouse Incognito: guest preview, OAuth `/__/auth/*`, messy CSV/XLSX + multi-sheet join, PPTX/PDF/HTML/recipe EN/AR/HI, `/receipt`+`/badge`, Pyodide opt-in & `saveData`, `/workspace` RBAC/API key/metrics/credits, Razorpay **test-mode** webhook replay & error refund); verify Env-Swap Checklist + counsel-reviewed DPDP notice before live billing.
  - *Files:* `plan.md`, `docs/privacy_audit.md`.
  - *Dependencies:* V3.P4.M1–M3. | *Agent:* qa-security-tester + main agent.
  - *Acceptance Criteria:* Zero failing CI/security checks; zero unverified public claims; rollback tag cut.

#### Phase 4 Security, Privacy & Render 512 MB Guardrails
- `BILLING_ENABLED=false` until KYC, GST, and test-mode webhook QA pass.
- Server-side SKU mapping; constant-time HMAC-SHA256 + DB `event_id` replay protection.
- Atomic reserve/commit/refund preserves `zero_error_penalty: true`.
- No secrets committed in `docker-compose.prod.yml`; Render 512 MB defaults untouched in `render.yaml`.

#### Phase 4 Verification & Exit Criteria
- **Automated tests:** `tests/test_credits_ledger.py` (new), `tests/test_billing_razorpay.py` (new), `tests/test_api_v1_pricing.py`.
- **Manual/E2E:** Test-mode Report Pack buy -> 5 credits -> errored job (still 5) -> completed job (4) -> replay webhook (still 4) -> unbranded `.pptx` unlocked.
- **Rollback Point:** Git tag `v3.4-phase4-monetization-oci`.

#### Phase 4 Out of Scope
- E2B microVMs, SOC 2 Type II, SSO/SAML/SCIM, native desktop/mobile apps, white-label BI API.

---

## 7. Env-Swap Production Launch Checklist (Portfolio Free → Paid / OCI)

| Env Var | Free / Portfolio (Render 512 MB) | Paid / Launch (OCI or Higher RAM) | Effect |
| :--- | :--- | :--- | :--- |
| `GEMINI_BACKEND` | `aistudio` | `aistudio` (Paid) or `vertex` | Client backend |
| `GEMINI_PAID_TIER` | `false` | `true` | Flips `privacy.html`, `/receipt`, `/badge`, `/api/payload`, logs |
| `GOOGLE_CLOUD_PROJECT` / `LOCATION` | *(blank)* / `global` | `<project>` / `<region>` | Required for `vertex` ZDR |
| `JOB_QUEUE_MODE` | `thread` | `redis` | Single proc → dedicated `jobs.worker` |
| `MAX_CONCURRENT_JOBS` / `GUNICORN_WORKERS` | `1` / `1` | `2–4` / `2–4` | VM-RAM-sized concurrency |
| `ENABLE_PERSISTENT_STORAGE` | `false` | `true` | Enables S3 `df_parquet` (`HIGH-06` fix) |
| `STORAGE_BUCKET` / `ENDPOINT_URL` / `REGION` | *(blank)* | R2 or OCI S3 target | Zero-code R2 ↔ OCI swap |
| `STORAGE_ACCESS_KEY_ID` / `SECRET_ACCESS_KEY` | *(blank)* | *(secret manager)* | Bucket-scoped credentials |
| `EMAIL_PROVIDER` | `web3forms` | `resend` or `brevo` | Owner form → user digests |
| `RESEND_API_KEY` / `BREVO_API_KEY` / `EMAIL_FROM` | *(blank)* | *(secret + verified sender)* | Transactional email |
| `SCHEDULE_WEBHOOK_SECRET` | *(blank)* | `>=32 random chars` | HMAC cron webhook |
| `ENABLE_CONNECTORS` / `CONNECTOR_ENCRYPTION_KEY` | `false` / *(blank)* | `true` / Fernet key | Needs `cryptography` approved |
| `BILLING_ENABLED` / `RAZORPAY_*` | `false` / *(blank)* | `true` / live secrets | After Razorpay KYC |
| `SITE_URL` | `https://autolysis.onrender.com` | `https://<custom-domain>` | Canonicals, badges, OAuth proxy |
| `COOKIE_SECURE` / `FLASK_DEBUG` / `REQUIRE_AUTH` | `true` / `false` / `true` | `true` / `false` / `true` | Security invariants |
| `SENTRY_DSN` / `METRICS_TOKEN` | *(optional / generated)* | Configured + rotated | Observability & `/metrics` auth |

---

## 8. Dependency Approval Table (Do Not Install Without Approval)

| Package / Asset | Phase | Purpose | Zero-Dep Alternative | Notes | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `boto3` | P1 | R2 / OCI S3 storage | **Stdlib SigV4 + `requests` (preferred)** | `boto3` adds ~60–100 MB image bloat | Pending choice |
| Resend/Brevo SDK | P1 | Transactional email | **REST via `requests` (preferred)** | Zero new deps | Use REST |
| `pptxgenjs` (CDN+SRI) | P2 | Client `.pptx` export | None compact | MIT, browser-only (`0 MB` server RAM), lazy-load | Pending approval |
| SheetJS (`xlsx`) CDN | P1 opt | Client XLSX sheet join | **Server `openpyxl` helper (preferred)** | Avoids extra CDN surface | Avoid if server works |
| `cryptography` | P3 | Fernet connector creds | **None** (never custom crypto) | Apache-2.0/BSD, ~10 MB+ wheel | Pending approval |
| `mcp` (`mcp[cli]`) | P3 | `autolysis-mcp` SDK | Separate `mcp_server/pyproject.toml` | MIT; **not** in Render `requirements.txt` | Pending approval |
| Pyodide CDN | P3 | Opt-in Stats Lab | None for full SciPy in browser | 20–40 MB wheels; CSP spike first | Pending approval |
| `razorpay` SDK | P4 | Orders & webhooks | **REST + stdlib `hmac` (preferred)** | Simpler webhook audit | Use REST |
| `requirements-dev.txt` | P4 | Split `pytest` / review `langchain*` | Existing `requirements.txt` | Smaller image & CVE surface | Pending approval |

---

## 9. Risk Register

| Risk | Likelihood | Impact | Mitigation |
| :--- | :--- | :--- | :--- |
| False "zero-training" claim on free AI Studio key | Medium | Critical | `is_paid_zero_training_tier()` defaults `false`; tests guard `/privacy`, `/receipt`, `/badge` |
| Pyodide requiring `'unsafe-eval'` CSP | High | High | Explicit spike in `V3.P3.M4.T1`; isolate in sandboxed origin/iframe, never weaken global CSP |
| Arabic/Hindi shaping issues in `.pptx` viewers | Medium | Medium | QA in 2+ viewers + PNG fallback slide option (`V3.P2.M1.T2`) |
| Double-debit / replay race in Report Pack ledger | Medium | High | Atomic DB tx + unique `event_id` table + concurrent test + error refund |
| S3 SigV4 implementation bug | Low–Med | Medium | Test against official SigV4 vectors + live R2/OCI smoke test |
| Render 512 MB OOM / cold-start SLA miss | High | High | Keep `thread` / `MAX_CONCURRENT_JOBS=1` on Render Free; OCI blueprint for workers/SLA |
| India DPDP Rules 2025 (May 13, 2027) | Medium | High | EN+HI draft notice + erasure flow in P1; counsel review before live billing |
| Solo-builder sprawl | High | High | Feature flags, Out-of-Scope lists, `.pptx` before Pyodide, Traps to Avoid |
| Hallucinated/stale public benchmark card | Medium | High | Tie card strictly to committed `evals/results/latest_public_summary.json` |
| `signInWithRedirect` `null` on `*.onrender.com` | High | Medium | Custom domain + `/__/auth/*` reverse-proxy blueprint (`V3.P1.M5.T3`) |

---

## 10. Suggestions, Not Approved

- Public `/changelog` tied to `evals/results/latest_public_summary.json` accuracy runs.
- PII-stripping anonymized share mode for public receipts/links.
- Academic cohort demo links (IITM / university instructors).
- Exporting DuckDB-WASM session query history into `.sql` recipe cells.

---

## 11. Decision & Change Log

| Date | Change / Decision | Rationale |
| :--- | :--- | :--- |
| 2026-12-28 | Completed Autolysis v2 5-phase plan (preserved in Baseline summary). | Core EDA, payload modal, jsPDF, DuckDB-WASM, preflight, verifier, 7-lang RTL, `/workspace`, badges. |
| 2026-12-29 | QA/security hardening + i18n parity + Lighthouse fixes committed (`c07f6ea`). | Clean working tree baseline before v3 planning. |
| 2026-12-29 | Replaced v2 plan with **4-phase Autolysis v3 Upgrade Plan** adopting all 5 founder decisions: env-swappable `GEMINI_PAID_TIER`/`vertex`, **"Auditable, Zero-Raw-Row AI Data Analysis"** lead ICP, **One-Off Report Pack Pass** (`BILLING_ENABLED=false`), Render Starter deferred + **OCI prod blueprint**, **`PptxGenJS` before deferred Pyodide Stats Lab**. | Closes `autolysis_market_research.md` critical privacy/export/monetization gaps at `$0` extra infra spend today. |
