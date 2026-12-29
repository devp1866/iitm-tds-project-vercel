# Autolysis v2 — 5-Phase Competitive Upgrade Implementation Plan

**Created:** 2026-12-28  
**Research basis:** `autolysis_competitive_research.md` (Dec 28, 2026)  
**Target positioning:** *"Zero-Leakage, Browser-Verifiable, Multilingual Automated EDA — upload messy files, get deterministic stats + audit-ready reports in 7 languages (including Arabic RTL), and optionally forget your data in 2 hours."*  
**Repo baseline:** `C:\PERSONAL\Projects\Machine Learning\iitm-tds-project-vercel`

---

## 1. Executive Overview, Goals & Non-Goals

### Goals
Close the trust, deliverable, ad-hoc Q&A, messy-file, localization, and monetization gaps identified in the competitive research while protecting Autolysis v2's three core moats:
1. **Privacy-first aggregate-only Fast mode** + default **2-hour ephemeral "Analyze & Forget"** lifecycle.
2. **Built-in 7-language i18n with Arabic RTL** (`en`, `es`, `hi`, `fr`, `de`, `pt`, `ar`).
3. **Low-cost automated EDA** running safely on **Render 512 MB RAM** (Singapore region) + Neon Postgres + Upstash Redis + Firebase Auth.

### Non-Goals (Explicitly Skip to Prevent Solo-Builder Sprawl)
- Full spreadsheet grid UI (Quadratic/Rows clone)
- Predictive AutoML model builders (Akkio clone)
- Custom LLM fine-tuning
- White-label embedded BI APIs (Polymer clone)
- Server-side arbitrary Python sandboxes (e.g., E2B) on free or low-tier plans
- Kaleido v1 / Chromium / Playwright headless rendering on Render 512 MB

### 5-Phase Dependency Flow

```mermaid
flowchart LR
  P1["Phase 1: Trust, Privacy Audit & Zero-Leakage Transparency"] --> P2["Phase 2: Rich Deliverables, Reproducible Code & Frictionless Auth"]
  P1 --> P3["Phase 3: Safe Local Agent Mode (DuckDB-WASM) & Multi-File Joins"]
  P2 --> P4["Phase 4: Messy Preflight, Numeric Verification & RTL/i18n Polish"]
  P3 --> P4
  P4 --> P5["Phase 5: Persistent Workspaces, Connectors, Pricing & Trust Badges"]
```

### Current Verified Baseline vs Target Architecture

```mermaid
flowchart TD
  subgraph Current["Current Verified Baseline (Render Free 512 MB)"]
    B1["Browser: Email/PW Auth, PapaParse Preview (auth-gated), Plotly, Chat SSE"] --> B2["Flask/Gunicorn (1w x 4t) + jobs.worker (dual process risk!)"]
    B2 --> B3["Polars + Pandas + sklearn (n_jobs=-1) + xhtml2pdf (no charts)"]
    B3 --> B4["Gemini 3.5 Flash-Lite (tier unverified, no payload viewer, no numeric check)"]
    B2 --> B5["Neon Postgres (no df_parquet col) + Upstash Redis (10 MB upload b64)"]
  end

  subgraph Target["Target Architecture (After Phase 5)"]
    T1["Browser: Email/PW + Google signInWithRedirect, Un-gated Preflight, jsPDF+Plotly.toImage, Interactive Cleaning Recipe"] --> T2["Lazy DuckDB-WASM Worker (single-threaded default, 0 raw rows leave device, multi-file joins)"]
    T1 --> T3["Flask/Gunicorn (bounded concurrency, single-proc default on 512 MB) + /api/v1 Workspace UI"]
    T3 --> T4["Polars/sklearn (RSS-capped) -> Strict Aggregate-Only Allowlist -> Gemini Paid/Vertex AI -> Numeric Verifier"]
    T3 --> T5["Default 2-hr Ephemeral State + Opt-In Persistent Workspaces, Read-Only Connectors & Audit Badges"]
  end
```

### Global CI/CD Gate (Mandatory Exit Requirement for Every Phase)
Mirroring `.github/workflows/python-app.yml`, every phase must pass **all** checks below before advancing:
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
# Plus any new JS files added in Phases 2–5 (add them to .github/workflows/python-app.yml!)
! git grep -En "AIzaSy[0-9A-Za-z_-]{20}|-----BEGIN [A-Z ]*PRIVATE KEY-----" -- ':!.env*' ':!tests/*' ':!.github/*'
SECRET_KEY=test_secret_key MAX_FILE_SIZE_MB=50 GOOGLE_API_KEY=dummy_token pytest tests/ --cov=services --cov=jobs --cov=app --cov-report=xml
```
Plus: Docker build check when `Dockerfile`/`requirements.txt`/`docker-entrypoint.sh` change, and Render config sanity check (`render.yaml` healthCheckPath `/health`).

---

## 2. Assumptions & Open Questions

### Assumptions
- Production hosting stays on **Render free tier (512 MB RAM, `region: singapore`)** through Phases 1–4. Phase 5 scheduled digests assume an upgrade to an always-on instance (e.g., Render Starter ~\$7+/mo) or external cron trigger.
- Existing `google-genai>=2.25.0`, `polars>=2.0.0`, `plotly>=5.22.0`, `scikit-learn>=1.5.0`, `Flask==3.0.3`, `gunicorn==22.0.0` remain pinned/unchanged unless explicitly approved.
- `ENABLE_AGENT_MODE` remains `false` in production (`render.yaml`) across all 5 phases; ad-hoc Q&A moves to browser-local DuckDB-WASM (Phase 3).
- No new paid SaaS dependencies are introduced in Phases 1–4 (except verifying/enabling Gemini Paid Tier billing, flagged below).

### Open Questions (Resolve Before Starting Phase 1)
1. **Resolved (2026-12-28):** Live Render `GOOGLE_API_KEY` is on **AI Studio Free Tier** (not a paid-tier project). `privacy.html` & `docs/privacy_audit.md` disclose this explicitly — do not claim "zero training" until Paid Tier billing or `GEMINI_BACKEND=vertex` is enabled.
2. **Resolved (2026-12-28):** Default `JOB_QUEUE_MODE=thread` + `MAX_CONCURRENT_JOBS=1` applied for Render 512 MB free tier (`jobs/worker.py` reserved for `>= 1 GB` RAM).
3. **Resolved (2026-12-28):** Replaced unused `html2pdf.bundle.min.js` in `templates/base.html` with pinned `jsPDF 4.2.1` (`cdnjs.cloudflare.com`, verified SRI `sha512-plOdviVmws4Y3JAvbnpfKb2hVxKM1lCwsi3vmElYRj+tiDLffZ4FVUj5a8vyKJ9pIgl8JCAHEJ4D1iUKBecswg==`) paired with `Plotly.toImage()` in `static/js/export.js`. (Patched `4.2.1` chosen because `2.5.1`/`2.5.2` have known CVEs.)
4. **Resolved (2026-12-28):** Razorpay chosen over Stripe India for future checkout (`₹0` monthly/setup; publicly self-serve vs Stripe India invite-only). `BILLING_ENABLED=false` stays off until KYC & live checkout are approved.
5. **Resolved (2026-12-28):** `dev@autolysis.app` removed from `templates/privacy.html` (unmonitored); all privacy/deletion requests now route to `/about#contact` (Web3Forms). Owner should verify `WEB3FORMS_KEY` delivers to an active inbox.

---

## 3. Progress Dashboard

| Phase | Title | Status | Gate Result | Rollback Tag |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Trust, Privacy Audit & Zero-Leakage Transparency | In progress | Code/tests/RSS/audit pass; browser QA pending | `v2.1-phase1-trust` |
| **Phase 2** | Rich Deliverables, Reproducible Code & Frictionless Auth | In progress | Code/tests/parity/XSS pass; browser QA & Firebase Console Google provider pending | `v2.2-phase2-exports` |
| **Phase 3** | Safe Local Agent Mode (DuckDB-WASM) & Multi-File Joins | In progress | Code/CSP/SQL-validator/tests/parity pass; live browser WASM QA & 20-Q benchmark pending | `v2.3-phase3-duckdb` |
| **Phase 4** | Messy Spreadsheet Preflight, Numeric Verification & RTL/i18n Polish | In progress | Code/eval(--dry-run 100%)/parity/tests pass; live browser RTL/Hindi visual QA & --live eval pending | `v2.4-phase4-quality` |
| **Phase 5** | Opt-In Persistent Workspaces, Connectors, Pricing & Trust Badges | In progress | Code/168 tests/eval/routes/parity pass; live browser QA, Neon Alembic dry-run, `cryptography` approval & checkout decision pending | `v2.5-phase5-saas` |

Statuses: `Not started`, `In progress`, `Blocked`, `Done`. Mark `Done` only with verified command output, commit, or user confirmation.

---

## 4. Issues & Flaws Found in Baseline Audit (Grounded in Actual Code)

1. **`templates/privacy.html` inaccuracies:** Claims uploads live *"in server memory"* (actually saved to `/tmp` by `app.py` and base64-queued in Upstash Redis up to `MAX_QUEUED_UPLOAD_MB=10` in `jobs/job_queue.py`) and claims *"no cookies beyond CSRF"* (omitting `guest_uid` and `demo_jobs` session keys in `services/auth.py`).
2. **Unenforced raw-row boundary in `summary_context`:** `services/analysis.py` (`build_analysis_context()`) stores `top_anomalies` (up to 5 raw rows) inside `context["anomaly_summary"]`. `services/llm.py` (`generate_story` / `_build_system_context`) does not currently include `top_anomalies`, but there is no centralized allowlist sanitizer or regression test preventing accidental leakage.
3. **Stale model labels across code/templates:** `templates/pdf_report.html` hardcodes *"Google Gemini 2.0 Flash — data-driven, no hallucinations"*; `jobs/job_queue.py` (`_build_full_readme`) hardcodes *"Gemini 3.8 Flash"*; `render.yaml` & `services/llm.py` default to `gemini-3.5-flash-lite` (with `_EXTRA_FALLBACKS` listing `gemini-3.7-flash`, `gemini-3.8-flash`). `templates/about.html` says *"CSV files supported"* only.
4. **Dual-process memory amplification on Render 512 MB:** `docker-entrypoint.sh` spawns both `python -m jobs.worker &` and `gunicorn --workers 1 --threads 4 --preload app:app`, duplicating heavy ML/data libraries inside 512 MB RAM.
5. **No job concurrency cap + `n_jobs=-1`:** `services/analysis.py` runs `IsolationForest(..., n_jobs=-1)` and NumPy KMeans broadcasting `X[:, None] - centroids[None]`, while Gunicorn (`--threads 4`) allows multiple concurrent analyses to hit peak RSS simultaneously.
6. **`df_parquet` not stored in Neon Postgres:** `models/db.py` `save_report()` omits `df_parquet` on Postgres inserts, so `has_cleaned_csv` in `/result/<job_id>` returns `False` when `DATABASE_URL` is configured.
7. **Unused PDF bloat:** `templates/base.html` loads `html2pdf.bundle.min.js` (0.10.1), `static/js/app.js` keeps unused `_applyPdfStyles()`, and `static/css/style.css` keeps unused `#pdf-light-clone` rules.
8. **Guest preview blocked prematurely:** `static/js/app.js` blocks guests in `initUploadZone()` / `_previewFile()` before client-side `PapaParse` preview runs.
9. **RTL styling incomplete:** `static/css/style.css` only flips `.chat-drawer`, `.chat-fab`, and modal/results headers under `[dir="rtl"]`; `static/js/charts.js` and `services/visualizations.py` do not mirror axes/legends or localize chart numerals, and `templates/pdf_report.html` lacks Arabic/Devanagari fonts & RTL styling.
10. **CSP missing WASM directives:** `app.py` `add_security_headers()` has `script-src 'self' 'unsafe-inline' https://www.gstatic.com https://cdn.plot.ly https://cdnjs.cloudflare.com;` without `'wasm-unsafe-eval'` or `worker-src`.

---

## 5. Phases, Tasks & Quality Gates

---

### Phase 1 — Trust, Privacy Audit & Zero-Leakage Transparency

- **Objective & User Value:** Eliminate the #1 credibility contradiction before marketing Autolysis as *"privacy-first"*: prove Gemini never trains on production inputs, align every legal/UI disclosure with real code behavior, let users **inspect the exact aggregate-only JSON payload** sent to Gemini, harden Render 512 MB RAM stability, and let guests preview files locally before creating an account. Closes competitive gap #2 (*raw-row privacy leakage & training anxiety*).
- **Estimated Effort:** 4–6 days (1 focused week).
- **Dependencies:** None (must complete before Phase 2–5).
- **Paid / Cost Warning:** ⚠️ Enabling Gemini **Paid Tier billing** (or Vertex AI) removes free-tier training on user inputs. Paid Tier is pay-per-token (`gemini-3.5-flash-lite` is low cost — set a monthly Google Cloud budget alert e.g. `\$5–\$10` before enabling). Verify current pricing on official Google Cloud/Gemini pricing pages before turning on billing.

#### Tasks

**Milestone 1.1 — Gemini Billing Audit, Vertex AI Readiness & Allowlist Guard**
- [x] **P1.M1.T1** Audit production Gemini API tier & add Vertex AI client toggle  
  - *Status note:* Free-tier AI Studio key confirmed by owner (2026-12-28) and disclosed in `templates/privacy.html` + `docs/privacy_audit.md`; Vertex AI toggle (`GEMINI_BACKEND=aistudio|vertex`) implemented and unit-tested. Upgrade to Paid Tier/Vertex AI before marketing zero-training claims.
  - *Goal:* Confirm Paid Tier billing on `GOOGLE_API_KEY` (document verification date & project tier without printing secrets) and add optional Vertex AI initialization in `services/llm.py` (`_get_client()`) using the verified `google-genai` SDK fields (`vertexai=True`, `project`, `location`) behind `GEMINI_BACKEND=aistudio|vertex`.
  - *Files:* `services/llm.py`, `.env.example`, `render.yaml`, `docs/privacy_audit.md` (new).
  - *Dependencies:* Open Question #1.
  - *Agent:* main agent.
  - *Acceptance Criteria:* `_get_client()` supports default API-key mode and Vertex AI mode (`GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`); startup logs `llm_backend` and `llm_model` (never keys); unit tests cover missing env vars for both backends.
- [x] **P1.M1.T2** Centralize strict aggregate-only LLM payload builder  
  - *Goal:* Add `build_safe_llm_payload(context: dict) -> dict` in `services/llm.py` that allowlists **only** aggregate fields (`filename`, `shape`, `columns`, `dtypes`, `numeric_aggregates`, `cat_aggregates`, `top_correlations`, `segment_comparisons`, `outliers`, `anomaly_summary` **excluding** `top_anomalies`, `clustering`, `cleaning_report`), and route `generate_story()`, `_build_system_context()`, and `analyze_column()` through it. Include a prompt-injection safety note and verify zero raw rows appear.
  - *Files:* `services/llm.py`, `tests/test_llm.py`.
  - *Dependencies:* None.
  - *Agent:* main agent.
  - *Acceptance Criteria:* `top_anomalies`, `df_parquet`, and any unknown keys are stripped from every Gemini request; unit test injects canary row strings into `top_anomalies` and asserts they never appear in the serialized prompt sent to mocked `generate_content` / `generate_content_stream`.

**Milestone 1.2 — Disclosure Alignment & "Inspect AI Payload" Modal**
- [x] **P1.M2.T1** Align privacy policy, PDF footer, README methodology & About copy with actual code  
  - *Status note:* Updated `privacy.html`, `pdf_report.html`, `services/pdf_export.py`, `jobs/job_queue.py`, `about.html`, `i18n.js`; removed unmonitored `dev@autolysis.app` in favor of `/about#contact` (Web3Forms).
  - *Goal:* Fix all factual drifts found in baseline audit: `/tmp` upload + immediate delete + 10 MB Redis queue TTL in `templates/privacy.html`; `guest_uid`/`demo_jobs` session cookies; actual `GEMINI_PRIMARY_MODEL` injected dynamically instead of hardcoded *"Gemini 2.0 Flash"* (`templates/pdf_report.html`) and *"Gemini 3.8 Flash"* (`jobs/job_queue.py` `_build_full_readme`); remove *"no hallucinations"* claim; update `templates/about.html` to list CSV/TSV/JSON/Parquet/XLSX; note Gemini tier accurately.
  - *Files:* `templates/privacy.html`, `templates/pdf_report.html`, `services/pdf_export.py`, `jobs/job_queue.py`, `templates/about.html`, `static/js/i18n.js` (update disclaimer keys if needed).
  - *Dependencies:* P1.M1.T1, Open Question #5.
  - *Agent:* main agent.
  - *Acceptance Criteria:* No hardcoded stale model names remain (`git grep -n "Gemini 2.0\|Gemini 3.8"`); `privacy.html` accurately describes `/tmp`, Redis 10 MB queue, 2-hr TTL, session cookies, and aggregate-only Gemini payload.
- [x] **P1.M2.T2** Expose `/api/payload/<job_id>` and build "Inspect AI Payload" modal  
  - *Goal:* Add authenticated endpoint `GET /api/payload/<job_id>` in `app.py` returning the exact JSON produced by `build_safe_llm_payload(context)` (owner-checked via `get_report_by_job(job_id, g.current_user["uid"])`, guest demo compatible). Add *"What gets sent to AI?"* button in results header (`templates/index.html`) and chat header (`chat-drawer`), opening an accessible modal showing formatted JSON, a **"0 raw rows included"** badge, and a copy button.
  - *Files:* `app.py`, `templates/index.html`, `static/js/app.js`, `static/css/style.css`, `static/js/i18n.js`.
  - *Dependencies:* P1.M1.T2.
  - *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* Modal works with keyboard (`Esc`, focus trap/return), dark theme contrast (WCAG 2.2 AA), RTL layout, and matches the exact bytes sent to Gemini; unauthenticated or cross-user requests return `401`/`404`.

**Milestone 1.3 — Render 512 MB RAM Safety Audit & Concurrency Guardrails**
- [x] **P1.M3.T1** Audit & cap peak RSS across worker, Polars/Pandas, sklearn & concurrency  
  - *Status note:* Also pre-sampled large Polars frames in `services/visualizations.py` before Pandas conversion, dropping 45.3 MB CSV peak RSS from **428.6 MB** to **388.1 MB** (`< 420 MB` target).
  - *Goal:*
    1. Make `JOB_QUEUE_MODE=thread` the safe default in `render.yaml` / `docker-entrypoint.sh` for 512 MB instances (with documented env switch to `auto`/`redis` for >=1 GB RAM).
    2. Add bounded semaphore (`MAX_CONCURRENT_JOBS=1` default) in `jobs/job_queue.py` returning `429` or clear queued message instead of OOMing.
    3. Set `IsolationForest(..., n_jobs=1)` and replace full `X[:, None] - centroids[None]` broadcast in `_kmeans()` with chunked/scikit-learn `KMeans(n_init=5)` in `services/analysis.py`; explicitly delete intermediate `df` / `pandas` frames and call `gc.collect()` in `jobs/job_queue.py` `finally`.
    4. Guard `/preview/xlsx` in `app.py` against decompression bombs / huge workbooks (cap `MAX_XLSX_PREVIEW_MB` and read only first 50 rows via `openpyxl` `iter_rows(max_row=51)`).
    5. Add RSS measurement helper script (`tests/bench_rss.py` new) logging peak RSS on 1 MB, 10 MB, and 45 MB CSVs.
  - *Files:* `render.yaml`, `docker-entrypoint.sh`, `jobs/job_queue.py`, `services/analysis.py`, `app.py`, `tests/bench_rss.py` (new).
  - *Dependencies:* Open Question #2.
  - *Agent:* main agent.
  - *Acceptance Criteria:* Single-process peak RSS stays **< 420 MB** on a 45 MB CSV with 1 active job; concurrent 2nd submission queues/returns graceful retry message without crashing; `/preview/xlsx` rejects oversized/bomb files cleanly.

**Milestone 1.4 — Un-gated Client-Side Guest File Preflight Preview**
- [x] **P1.M4.T1** Allow guests to drop CSV/TSV/JSON locally for preflight preview before auth  
  - *Goal:* Modify `initUploadZone()` and `_previewFile()` in `static/js/app.js` so guests can drop/pick a local CSV/TSV/JSON file and inspect schema, types, sample values, and missing % in `#schema-preview-overlay` **with zero bytes uploaded**. Change the modal primary button for guests to *"Sign in to Analyze"* (preserving demo CSV submission via `/submit/demo`). Add clearer recovery hints for encoding errors, empty files, 413 too-large, and timeouts.
  - *Files:* `static/js/app.js`, `templates/index.html`, `static/js/i18n.js`.
  - *Dependencies:* None.
  - *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* Unsigned visitor drops a CSV -> sees local schema preview with **0 network requests** to `/submit` or `/preview/xlsx`; clicking *"Sign in to Analyze"* opens auth modal; XLSX/Parquet guests see clear note that full preview requires sign-in (or demo CSV).

#### Phase 1 Security, Privacy & Render 512 MB Guardrails
- No API keys or service-account JSONs printed, logged, or returned in `/api/payload/<job_id>`.
- `/api/payload/<job_id>` enforces ownership (`owner_id` match) and `Cache-Control: no-store`.
- Strict allowlist strips `top_anomalies`, `df_parquet`, and unknown keys before Gemini calls.
- Single-process default on Render 512 MB + `MAX_CONCURRENT_JOBS=1` + `n_jobs=1` prevents OOM crashes.
- Guest preflight never transmits local file bytes to the server.

#### Phase 1 Verification & Exit Criteria
- **Automated tests (add in `tests/test_llm.py`, `tests/test_payload_api.py` new, `tests/test_analysis.py`):**
  - Canary test asserting `top_anomalies` rows never appear in `build_safe_llm_payload()`, `generate_story()`, or `chat_with_data()`.
  - `/api/payload/<job_id>` returns `401` unauthenticated, `404` cross-user, `200` owner/guest-demo with `Cache-Control: no-store`.
  - `Vertex AI` client init mock test (`GEMINI_BACKEND=vertex`).
  - Concurrency semaphore test and `_kmeans` memory-safe output parity test.
- **Manual / UI / a11y checks:** Open "Inspect AI Payload" modal with mouse & keyboard (`Tab`, `Enter`, `Esc`), verify RTL rendering (`lang=ar`), test guest drag-and-drop CSV with Network tab open (0 upload requests), test invalid/empty/latin-1/oversized CSV error recovery.
- **CI Gate:** Run full Global CI/CD Gate + `python tests/bench_rss.py` confirming peak RSS `< 420 MB` on 45 MB CSV.
- **Success Metrics:** 0 raw rows in AI payload audit; 0 OOMs on 45 MB benchmark; live Render `GOOGLE_API_KEY` confirmed Paid Tier (or Vertex AI configured).
- **Rollback Point:** Git tag `v2.1-phase1-trust`.

#### Phase 1 Out of Scope
- Chart-embedded PDF export, DuckDB-WASM, Google OAuth, messy Excel auto-repair, workspace UI.

---

### Phase 2 — Rich Deliverables, Reproducible Code & Frictionless Auth

- **Objective & User Value:** Give users share-ready visual deliverables (charts inside PDF + standalone interactive `.html`), **zero-token reproducible `.py`/`.ipynb`/`.sql` recipes**, an **interactive toggleable cleaning checklist with diff/undo**, and **1-click Google OAuth** (`signInWithRedirect` for future COOP/WASM safety). Closes competitive gaps #3 (*polished deliverables*), #4 (*low-friction onboarding*), #5 (*inspectable checkpoints*), and #6 (*reproducible exit without lock-in*).
- **Estimated Effort:** 1.5–2 weeks.
- **Dependencies:** Phase 1 complete (`v2.1-phase1-trust`).
- **Paid / Cost Warning:** **\$0 extra infra** (all PDF/HTML/recipe generation runs client-side with 0 server RAM and 0 LLM tokens).

#### Tasks

**Milestone 2.1 — Client-Side Chart-Embedded PDF & Standalone HTML Export**
- [x] **P2.M1.T1** Replace unused `html2pdf.js` with pinned `jsPDF` + `Plotly.toImage()` PDF builder  
  - *Goal:* Remove unused `html2pdf.bundle.min.js` from `templates/base.html` and dead `_applyPdfStyles()`/`#pdf-light-clone` from `static/js/app.js` & `static/css/style.css`. Add pinned `jsPDF` CDN script with SRI hash (confirm exact version/SRI & add to CSP if external CDN differs from `cdnjs.cloudflare.com`). Create `static/js/export.js` (new) that renders a clean light-theme multi-page PDF with cover metadata, cleaning summary, AI narrative, numeric stats table, anomaly summary, and **embedded high-res PNG charts via `Plotly.toImage(el, { format: 'png', scale: 2, width: 800, height: 420 })`**. **Explicitly avoid Kaleido v1 / Chromium / Playwright on Render 512 MB.** Keep server `/export/pdf/<job_id>` as an API/no-JS fallback.
  - *Files:* `templates/base.html`, `static/js/export.js` (new), `static/js/charts.js`, `static/js/app.js`, `static/css/style.css`, `.github/workflows/python-app.yml` (add `node --check static/js/export.js`).
  - *Dependencies:* Open Question #3.
  - *Agent:* main agent + ui-ux-designer.
  - *Acceptance Criteria:* Exporting a report with 6+ charts produces a valid PDF containing all rendered charts, **0 MB extra server RAM**, and finishes in **< 3 seconds** on desktop; gracefully handles a chart failure without aborting the PDF.
- [x] **P2.M1.T2** Add standalone interactive `.html` report export  
  - *Goal:* In `static/js/export.js`, build a self-contained `.html` download containing escaped report markdown, summary stats, anomalies, methodology, cleaning recipe, and interactive Plotly figure JSON (sanitized against `</script>` injection!). Let users share/archive reports offline without relying on the 2-hr TTL link.
  - *Files:* `static/js/export.js`, `templates/index.html` (add Export menu button), `static/js/i18n.js`.
  - *Dependencies:* P2.M1.T1.
  - *Agent:* main agent.
  - *Acceptance Criteria:* Downloaded `.html` opens offline/locally in browser, renders tables & interactive charts cleanly, and passes XSS check with malicious column name `</script><script>alert(1)</script>`.

**Milestone 2.2 — Deterministic Reproducible `.py` / `.ipynb` / `.sql` Export (0 LLM Tokens)**
- [x] **P2.M2.T1** Implement deterministic code recipe generator service & endpoint  
  - *Goal:* Create `services/recipe_export.py` (new) emitting reproducible **Python script (`.py`)**, **Jupyter notebook (`.ipynb` v4 JSON)**, and **DuckDB/SQL script (`.sql`)** directly from `context` (cleaning recipe steps, IQR fences, Isolation Forest params including `contamination_used`/`random_state=42`, KMeans `k`, Polars aggregations, and Plotly chart specs) using **0 LLM tokens** and strict string/identifier escaping (safe quoting for column names/filenames — no code injection!). Expose `GET /export/recipe/<job_id>?format=py|ipynb|sql` (owner-checked) or generate directly client-side from `currentResults` (preferred for 0 server load).
  - *Files:* `services/recipe_export.py` (new), `app.py`, `static/js/export.js`, `templates/index.html`, `tests/test_recipe_export.py` (new).
  - *Dependencies:* None.
  - *Agent:* main agent.
  - *Acceptance Criteria:* Generated `.py` passes `python -m py_compile` and AST parse even with adversarial column names (quotes, newlines, backticks); generated `.ipynb` validates against minimal nbformat v4 schema; `.sql` uses proper double-quoted identifiers.

**Milestone 2.3 — Interactive Toggleable Cleaning Checklist, Diff, Undo & JSON Recipe**
- [x] **P2.M3.T1** Upgrade `services/cleaning.py` to structured rule-based recipe engine  
  - *Goal:* Refactor `auto_clean()` in `services/cleaning.py` to accept an optional `recipe: dict` controlling individual rules: `drop_high_null_cols` (configurable threshold, default `0.85`), `trim_whitespace`, `impute_numeric_median`, `parse_dates`, `cast_numeric_strings`, `dedupe_rows`. Preserve default backward compatibility when `recipe=None`. Return per-rule before/after stats (`rows_before`, `rows_after`, `nulls_before`, `nulls_after`, `affected_columns`, `enabled`).
  - *Files:* `services/cleaning.py`, `jobs/job_queue.py`, `app.py` (`/submit` parses optional `cleaning_recipe` JSON), `tests/test_cleaning.py`.
  - *Dependencies:* None.
  - *Agent:* main agent.
  - *Acceptance Criteria:* Each rule can be toggled independently; invalid recipe JSON returns `400`; existing `test_auto_clean_handles_empty_dataframe` still passes plus new tests for every rule & idempotency.
- [x] **P2.M3.T2** Build toggleable cleaning checklist UI with before/after diff, undo & JSON recipe export/import  
  - *Goal:* In `#schema-preview-overlay` and `#cleaning-summary-banner`, render interactive checkboxes for the cleaning rules showing live **client-side preview diff** (on the parsed preview rows for CSV/TSV/JSON — instant before/after row & null counts!), an **Undo / Reset** button, and **Export/Import JSON Recipe** buttons. Also add client-side CSV cleaning download fallback (addressing Postgres `df_parquet` omission so cleaned CSV export works reliably even on Neon free tier for small files!).
  - *Files:* `templates/index.html`, `static/js/app.js`, `static/js/export.js`, `static/css/style.css`, `static/js/i18n.js`.
  - *Dependencies:* P2.M3.T1.
  - *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* Toggling any rule updates before/after diff preview immediately; Undo restores original preview state; JSON recipe exports/imports cleanly and validates schema before applying; formula-injection neutralization matches `sanitize_csv_frame()` in `services/analysis.py`.

**Milestone 2.4 — Firebase Google OAuth (`signInWithRedirect`)**
- [x] **P2.M4.T1** Add Google Sign-In button using `signInWithRedirect` in `static/js/auth.js`  
  - *Goal:* Add Firebase `GoogleAuthProvider` button to `#auth-modal-overlay` (`templates/base.html`) wired in `static/js/auth.js` using **`auth.signInWithRedirect(provider)` + `auth.getRedirectResult()`** (explicitly avoiding `signInWithPopup` so future COOP/COEP headers for threaded WASM won't break auth). Handle errors gracefully (`auth/account-exists-with-different-credential`, `auth/popup-blocked` fallback copy, `auth/network-request-failed`, cancelled redirect). Document Firebase Console Google provider enablement & authorized domain step in `README.md`.
  - *Files:* `static/js/auth.js`, `templates/base.html`, `static/css/style.css`, `README.md`, `services/auth.py` (verify Google-verified email claim works with `REQUIRE_VERIFIED_EMAIL=true`).
  - *Dependencies:* Firebase Console Google Sign-In enabled by user.
  - *Agent:* main agent.
  - *Acceptance Criteria:* Google sign-in completes redirect round-trip, preserves `guest_uid` transition cleanly (emits `autolysis:auth-changed`), passes ID token to `authenticatedFetch()`, and works cleanly even when `Cross-Origin-Opener-Policy: same-origin` is tested manually in dev headers.

#### Phase 2 Security, Privacy & Render 512 MB Guardrails
- Zero server-side Chromium/Kaleido; PDF and HTML generation use **0 MB server RAM**.
- Standalone `.html` export escapes `</script>` and untrusted dataset strings using `escapeHtml` / `DOMPurify`.
- `.py`/`.ipynb`/`.sql` exports strictly escape column names and filenames (preventing code/SQL injection when a user runs the downloaded recipe).
- Imported JSON cleaning recipes are validated against a strict allowlist (type/range checks, ignore unknown keys).
- Google OAuth uses `signInWithRedirect` and respects `REQUIRE_VERIFIED_EMAIL=true`.

#### Phase 2 Verification & Exit Criteria
- **Automated tests:**
  - `tests/test_recipe_export.py` (new): AST/compile check on `.py` with adversarial column names (`a'); import os; #`, Arabic/Hindi names); `.ipynb` JSON schema check; `.sql` quoting check.
  - `tests/test_cleaning.py`: unit tests for all 6 toggleable rules, before/after diff accuracy, empty/all-null frames, invalid recipe rejection.
  - `tests/test_export_security.py` (new): XSS escaping checks on standalone HTML / CSV formula prefixes.
- **Manual / UI / a11y checks:** Export PDF with 6+ charts (verify charts present & light-theme readable, `<3s` desktop), open standalone `.html` offline, toggle/undo cleaning rules + export/re-import JSON recipe, complete Google OAuth sign-in + sign-out on desktop & mobile viewport (375 px).
- **CI Gate:** Full Global CI/CD Gate (including `node --check static/js/export.js`).
- **Regression Check:** Re-run Phase 1 "Inspect AI Payload" modal & guest preview checks.
- **Success Metrics:** 0 server OOMs during PDF export; ≥90% exported PDFs include all rendered charts; <3s desktop PDF export; target 2× sign-up → first custom upload conversion post-OAuth.
- **Rollback Point:** Git tag `v2.2-phase2-exports`.

#### Phase 2 Out of Scope
- DuckDB-WASM execution, multi-file joins, messy Excel auto-repair, Arabic PDF glyph shaping (handled in Phase 4).

---

### Phase 3 — Safe Local Agent Mode (DuckDB-WASM) & Multi-File Joins

- **Objective & User Value:** Solve Autolysis's #1 product weakness (`ENABLE_AGENT_MODE=false`) **without** server RCE, server RAM spikes, or raw-row leakage: lazy-load single-threaded DuckDB-WASM in a Web Worker so Gemini generates **read-only SQL** from schema+stats only, and the browser executes it locally on the user's device. Add multi-file CSV / multi-sheet XLSX joins with auto-detected join keys and fan-out duplicate warnings. Closes competitive gaps #1 (*working code execution*) and #2 (*multi-table/multi-sheet joins*).
- **Estimated Effort:** 3–4 weeks.
- **Dependencies:** Phase 1 complete (`v2.1-phase1-trust`). Phase 2 recommended first so Google OAuth (`signInWithRedirect`) and export helpers exist.
- **Paid / Cost Warning:** **\$0 extra server infra** (execution runs on user CPU/RAM; Gemini only receives schema+stats per query — minor token usage).

#### Tasks

**Milestone 3.1 — CSP Update & Lazy-Loaded Single-Threaded DuckDB-WASM Worker**
- [x] **P3.M1.T1** Update CSP in `app.py` with `'wasm-unsafe-eval'` (NOT `'unsafe-eval'`)  
  - *Goal:* Update `Content-Security-Policy` in `app.py` `add_security_headers()` to add `'wasm-unsafe-eval'` to `script-src`, add `worker-src 'self' blob:`, and allowlist the exact pinned DuckDB-WASM CDN origin (e.g., jsDelivr pinned version) or self-hosted static assets under `static/wasm/` (verify bundle size against `.dockerignore`/Render image budget). **Do NOT add broad `'unsafe-eval'`, and do NOT enable global COOP/COEP** so single-threaded WASM works everywhere without breaking Firebase/Plotly/CDNs.
  - *Files:* `app.py`, `tests/test_security_headers.py` (new).
  - *Dependencies:* None.
  - *Agent:* main agent.
  - *Acceptance Criteria:* Response CSP contains `'wasm-unsafe-eval'` and `worker-src 'self' blob:`, and strictly does **not** contain `'unsafe-eval'`.
- [x] **P3.M1.T2** Build lazy-loaded DuckDB-WASM Web Worker engine  
  - *Goal:* Create `static/js/duckdb_worker_client.js` (new) that loads DuckDB-WASM **only when the user enables Local Agent Mode or Multi-File Join** (never on initial landing page load!). Force single-threaded MVP bundle (`eh`/`mvp` auto-selected without `SharedArrayBuffer`), register uploaded `File` objects directly in-browser (`CSV`, `TSV`, `JSON`, `Parquet`; convert `XLSX` sheets via SheetJS/server-parsed preview as needed), enforce read-only SQL allowlist validation (`SELECT` / `WITH` only — block `COPY`, `ATTACH`, `INSTALL`, `LOAD`, `CREATE`, `DROP`, `INSERT`, `UPDATE`, `DELETE`, `PRAGMA`, `httpfs`, external URLs), and enforce a **query timeout (10 s)** and **row output cap (1,000 rows)**.
  - *Files:* `static/js/duckdb_worker_client.js` (new), `static/js/chat.js`, `templates/index.html`, `.github/workflows/python-app.yml`.
  - *Dependencies:* P3.M1.T1.
  - *Agent:* main agent.
  - *Acceptance Criteria:* Initial page load downloads `0 KB` of `.wasm`; enabling Local Agent initializes DuckDB-WASM in worker without blocking UI; destructive/network SQL statements are rejected before execution; worker terminates/recovers cleanly on timeout.

**Milestone 3.2 — Read-Only SQL Generation Endpoint & Visible SQL/Result UI**
- [x] **P3.M2.T1** Add `/chat/sql` endpoint returning validated read-only DuckDB SQL  
  - *Goal:* Add `POST /chat/sql` in `app.py` + `generate_sql_query(context, question, tables_schema)` in `services/llm.py`. Gemini receives **only** table names, column names/dtypes, sample summary stats (via `build_safe_llm_payload()`), and the user's question — **0 raw rows**. Return structured JSON `{ "sql": "...", "explanation": "...", "suggested_chart": { "type": "bar|line|scatter|table", "x": "...", "y": "..." } }`. Validate SQL server-side (single statement, starts with `SELECT` or `WITH`, block forbidden keywords/URLs/comments tricks) before returning.
  - *Files:* `app.py`, `services/llm.py`, `services/sql_validator.py` (new), `tests/test_sql_validator.py` (new).
  - *Dependencies:* P1.M1.T2.
  - *Agent:* main agent.
  - *Acceptance Criteria:* Adversarial SQL injection/exfiltration tests (`COPY TO`, `read_csv_auto('http://...')`, `SELECT 1; DROP TABLE t`, `PRAGMA`) are rejected with `400`; Gemini receives zero raw rows; rate-limited cleanly (`@limiter.limit("30 per hour")`).
- [x] **P3.M2.T2** Wire Local Agent Mode into Chat Drawer with visible SQL, result table & chart  
  - *Goal:* Update `static/js/chat.js` and `templates/index.html` so *"Local SQL Agent"* replaces the disabled Python agent toggle when compatible browser is detected. Show: (a) collapsible **exact SQL executed** with copy button, (b) **scrollable result table** (escaped via `escapeHtml`), (c) optional **inline Plotly mini-chart** rendered from result rows, and (d) explicit **"Executed locally — 0 raw rows sent to AI"** badge. Handle SQL runtime error with 1 automatic bounded self-correction retry (sending **only** the DuckDB error message + schema, never rows!).
  - *Files:* `static/js/chat.js`, `static/js/charts.js`, `templates/index.html`, `static/css/style.css`, `static/js/i18n.js`.
  - *Dependencies:* P3.M1.T2, P3.M2.T1.
  - *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* Exact ad-hoc queries (e.g., *"sum mrr_usd by region where seats > 10"*) return exact computed answers; Network tab confirms **0 raw rows** leave the browser; SQL syntax error retries once and falls back gracefully to Fast mode with clear explanation.

**Milestone 3.3 — Multi-File CSV & Multi-Sheet XLSX Joins**
- [x] **P3.M3.T1** Build in-browser multi-file / multi-sheet join assistant  
  - *Goal:* Allow attaching **2–3 CSV/TSV/Parquet files** (or multiple XLSX sheets) in `#schema-preview-overlay`. Auto-detect candidate join keys (exact/normalized column name match + high value overlap % computed locally in DuckDB-WASM). Let user pick join type (`LEFT`, `INNER`, `FULL`), preview joined row count **before** running, and display a clear **fan-out / duplicate-key warning** if `joined_rows > max(left_rows, right_rows) * 1.05` or duplicate keys exist. Let user analyze the joined dataset in Fast mode (exported cleaned CSV) or query it directly in Local SQL Agent.
  - *Files:* `static/js/join_assistant.js` (new), `static/js/duckdb_worker_client.js`, `static/js/app.js`, `templates/index.html`, `static/css/style.css`, `.github/workflows/python-app.yml`.
  - *Dependencies:* P3.M1.T2.
  - *Agent:* main agent + ui-ux-designer.
  - *Acceptance Criteria:* Joining 2 CSVs with unique keys yields exact expected rows; joining 2 CSVs with duplicate keys triggers visible fan-out warning with exact duplicate count & multiplier; works cleanly without uploading raw files to Render unless user clicks *"Analyze Joined Data"*.

**Milestone 3.4 — Mobile / Low-Bandwidth Progressive Fallback**
- [x] **P3.M4.T1** Auto-detect constrained devices and keep Fast mode as safe default  
  - *Goal:* Guard DuckDB-WASM initialization with `navigator.deviceMemory` (`<= 2 GB` warning), `navigator.connection?.saveData`, `effectiveType === '2g'|'3g'`, WebAssembly support check, and file-size cap (`> 50 MB` browser warning). Keep Fast mode as default on mobile; show clear size disclosure before downloading the WASM binary (~4–20 MB+ cached by browser).
  - *Files:* `static/js/duckdb_worker_client.js`, `static/js/chat.js`, `static/js/i18n.js`.
  - *Dependencies:* P3.M1.T2.
  - *Agent:* main agent.
  - *Acceptance Criteria:* Disabling `WebAssembly` or simulating `saveData=true` gracefully disables Local SQL toggle with a helpful tooltip and keeps Fast mode working seamlessly with zero console errors.

> **Optional Phase 3b Note — Pyodide Worker (Deferred):**  
> **Only after** DuckDB-WASM ships and stabilizes, evaluate lazy-loading Pyodide in a separate Web Worker for client-side `scipy`/`statsmodels` tests (e.g., t-test, ANOVA, chi-square) on small datasets (< 100–200 MB browser RAM). Gate with strict file-size cap (≤ 20 MB CSV) and zero tab crashes. **Do not start in Phase 3.**

#### Phase 3 Security, Privacy & Render 512 MB Guardrails
- **CSP:** `'wasm-unsafe-eval'` only — **never** `'unsafe-eval'`. Strict `worker-src 'self' blob:`.
- **SQL Sandbox:** Dual validation (server-side `services/sql_validator.py` + client-side pre-exec check) blocking DDL/DML, `COPY`, `ATTACH`, `LOAD`, `INSTALL`, `PRAGMA`, `httpfs`, and external file/URL functions.
- **Zero-leakage invariant:** Neither `/chat/sql` nor error self-correction sends raw rows or sample query results to Gemini.
- **Server RAM:** 0 MB added to Render 512 MB (WASM runs strictly in browser).
- **XSS:** Query result tables rendered via `textContent` / `escapeHtml()`.

#### Phase 3 Verification & Exit Criteria
- **Automated tests:**
  - `tests/test_sql_validator.py` (new): 25+ test cases covering valid `SELECT`/`WITH`/CTEs/window funcs and malicious `COPY`, `PRAGMA`, multi-statement `;`, comment bypasses, `read_csv('http://...')`.
  - `tests/test_security_headers.py` (new): verifies CSP contains `'wasm-unsafe-eval'` and forbids `'unsafe-eval'`.
  - Manual/scripted 20-question accuracy benchmark against DuckDB-WASM using `sample_saas_orders.csv` + 1 multi-table fixture.
- **Manual / UI / E2E checks:** Verify **0 KB `.wasm` downloaded** on initial load; verify **0 raw rows sent** in DevTools Network tab on `/chat/sql`; test multi-file join with duplicate keys (fan-out warning visible); test mobile viewport / simulated `saveData` fallback.
- **CI Gate:** Full Global CI/CD Gate (including `node --check` for `duckdb_worker_client.js` and `join_assistant.js`).
- **Regression Check:** Re-run Phase 1 & Phase 2 export/auth checks (ensure Google `signInWithRedirect` still functions with updated CSP).
- **Success Metrics:** ≥90% exact-answer accuracy on 20-question benchmark; **0 raw rows** sent to LLM in Network tab; clean join completion + fan-out warning accuracy on test fixtures; 0 tab crashes on 20 MB CSV on desktop.
- **Rollback Point:** Git tag `v2.3-phase3-duckdb`.

#### Phase 3 Out of Scope
- Pyodide worker (Phase 3b deferred), cloud Python microVMs (E2B), 4+ table graph joins, live database connectors (Phase 5).

---

### Phase 4 — Messy Spreadsheet Preflight, Numeric Verification & RTL/i18n Polish

- **Objective & User Value:** Eliminate the #1 failure mode of AI data tools (*messy real-world spreadsheets & hallucinated magnitudes*) and turn Autolysis's **7-language + Arabic RTL** lead into a polished, defensible moat. Closes competitive gaps around messy spreadsheets, black-box hallucinations, and broken Arabic RTL/Hindi UX.
- **Estimated Effort:** 2.5–3.5 weeks.
- **Dependencies:** Phase 2 & Phase 3 complete (`v2.3-phase3-duckdb`).
- **Paid / Cost Warning:** Minimal Gemini API cost to run the 15–20 dataset eval harness (estimate < `\$0.25–\$1.00/run` on `gemini-3.5-flash-lite`; run on demand / release tags, **not** every PR commit!).

#### Tasks

**Milestone 4.1 — Messy Spreadsheet Preflight Detector & 1-Click Fixes**
- [x] **P4.M1.T1** Build `services/messy_preflight.py` (new) detector & repair helpers  
  - *Goal:* Detect and offer reversible 1-click fixes for:
    1. **Merged headers** (openpyxl merged cell ranges unmerged + forward-filled or combined `Group__Metric`)
    2. **Title/metadata rows above headers** (auto-detect true header row within first 15 rows by string/density heuristic)
    3. **Blank separator rows / footer totals rows** (`Total`, `Subtotal`, `Grand Total` detection)
    4. **Mixed currency strings** (`\$1,234.56`, `₹50,000`, `€120,50`, `AED 450`) -> strip symbol + preserve currency metadata note
    5. **Mixed date formats** (`DD/MM/YYYY` vs `MM/DD/YYYY` ambiguity flagging + ISO parsing)
    6. **Locale decimals** (`1.234,56` European/Latin format vs `1,234.56` US/UK format)
  - *Files:* `services/messy_preflight.py` (new), `services/analysis.py` (`read_dataset()` accepts optional preflight fix spec), `app.py` (`/preview/xlsx` returns detected `messiness_issues`), `tests/test_messy_preflight.py` (new).
  - *Dependencies:* None.
  - *Agent:* main agent.
  - *Acceptance Criteria:* Correctly detects all 6 messiness classes on a fixed suite of 15 messy test fixtures; applying 1-click fix converts cleanly to typed Polars columns without silently dropping valid rows.
- [x] **P4.M1.T2** Surface messiness warnings & 1-click fixes in `#schema-preview-overlay`  
  - *Goal:* Mirror lightweight CSV/TSV detectors client-side in `static/js/app.js` (header offset, blank separator rows, currency strings, locale decimals) and render server-returned XLSX issues inside `#schema-preview-overlay` with a toggleable *"Apply recommended fixes"* bar integrated with the Phase 2 cleaning recipe JSON.
  - *Files:* `static/js/app.js`, `templates/index.html`, `static/css/style.css`, `static/js/i18n.js`.
  - *Dependencies:* P4.M1.T1, P2.M3.T2.
  - *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* User sees plain-language issue badges (e.g., *"Title rows detected (skip top 3 rows)"*, *"Locale decimals `1.234,56` detected in `revenue`"*), can toggle each fix on/off, and passes the chosen spec into `/submit`.

**Milestone 4.2 — Deterministic Numeric Verification Guardrail**
- [x] **P4.M2.T1** Implement post-check verifier matching Gemini numeric claims to Polars stats  
  - *Goal:* Create `services/numeric_verifier.py` (new) extracting numeric claims from `generate_story()` markdown (inline `[col: mean=..., n=..., nulls=...]` citations + column/metric pairs like `mean`, `median`, `max`, `min`, `std`, `correlation`, `rows`, `anomalies`). Compare each value against `build_safe_llm_payload(context)` within `±1%` or rounding precision. On mismatch: run **at most 1** strict regeneration pass with mismatched claims + ground-truth stats; if still unverified, mark *"⚠ unverified — check Stats tab"* and increment a counter in `services/metrics.py`.
  - *Files:* `services/numeric_verifier.py` (new), `services/llm.py`, `services/metrics.py`, `jobs/job_queue.py`, `tests/test_numeric_verifier.py` (new).
  - *Dependencies:* P1.M1.T2. | *Agent:* main agent.
  - *Acceptance Criteria:* Synthetic hallucinations caught 100%; valid rounded numbers (`1,500,000` vs `1500000.2`) pass; locale decimals handled; max 1 retry.

**Milestone 4.3 — Fixed 15–20 Dataset Accuracy & Hallucination Eval Harness**
- [x] **P4.M3.T1** Build offline reproducible eval harness (`evals/`)  
  - *Goal:* Create `evals/run_eval.py` (new) + `evals/datasets_manifest.json` (new) with **18 fixed datasets** (clean SaaS, currencies, European decimals, multi-header XLSX, high-null, skewed outliers, time series, Arabic/Hindi headers, categorical-only, `<10` rows). Fix seeds, version `PROMPT_VERSION`, log model ID, latency, tokens, EDA pass rate, numeric hallucination rate, and DuckDB-WASM score (no PII).
  - *Files:* `evals/run_eval.py` (new), `evals/datasets_manifest.json` (new), `evals/README.md` (new).
  - *Dependencies:* P4.M1.T1, P4.M2.T1. | *Agent:* qa-tester + main agent.
  - *Acceptance Criteria:* `python evals/run_eval.py --dry-run` passes offline in CI (0 API calls); live mode exits non-zero if hallucination rate `>= 2%` or messy-file crash rate regresses.

**Milestone 4.4 — Full Arabic RTL & Hindi Chart/Legend/Axis/PDF Bidi Polish**
- [x] **P4.M4.T1** Mirror Plotly charts & localize labels/numerals across all 7 locales  
  - *Goal:* Add missing Phase 1–4 translation keys across all 7 locales (`en`, `es`, `hi`, `fr`, `de`, `pt`, `ar`) in `static/js/i18n.js` and localize `TYPE_LABELS` in `static/js/charts.js`. For `ar`, mirror Plotly layout (`yaxis.side='right'`, `legend.x=1`, `legend.xanchor='right'`, `hoverlabel.align='right'`, reverse categorical axis where appropriate) and re-render on language change. For `hi`, verify Devanagari rendering and `Intl.NumberFormat('hi-IN')` grouping.
  - *Files:* `static/js/charts.js`, `static/js/i18n.js`, `static/css/style.css`.
  - *Dependencies:* None. | *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* Dynamic RTL flip on charts, modals, tables, and chat drawer with zero clipped text; `hi-IN` digit grouping works; all 7 locales have 100% key parity with `en`.
- [x] **P4.M4.T2** Fix Arabic RTL + Hindi mixed-script rendering in client PDF & HTML exports  
  - *Goal:* Update `static/js/export.js` to set `dir="rtl"` and load/embed Arabic & Devanagari font fallback (e.g., `Noto Sans Arabic` / `Noto Sans Devanagari` or canvas-rendered blocks since `jsPDF` built-in Helvetica breaks Arabic shaping/Devanagari) with `<bdi>`/`dir="ltr"` isolation for numbers/code. Inherit `dir`/`lang` in standalone `.html` export.
  - *Files:* `static/js/export.js`, `templates/base.html`.
  - *Dependencies:* P2.M1.T1, P4.M4.T1. | *Agent:* ui-ux-designer + qa-tester.
  - *Acceptance Criteria:* Visual QA confirms readable connected Arabic glyphs, mixed Arabic+English tables, and Hindi Devanagari in PDF and standalone `.html` across all 7 locales.

#### Phase 4 Security, Privacy & Render 512 MB Guardrails
- Bound XLSX `merged_cells` loops in `messy_preflight.py` to prevent workbook DoS.
- Safe non-backtracking regexes in `numeric_verifier.py`; cap retries at 1.
- Eval fixtures contain synthetic/public data only — no real user data or secrets.

#### Phase 4 Verification & Exit Criteria
- **Automated tests:** `tests/test_messy_preflight.py` (new, 6 classes / 15 fixtures), `tests/test_numeric_verifier.py` (new), `tests/test_i18n_parity.py` (new), `python evals/run_eval.py --dry-run`.
- **Manual / Visual QA:** Inspect UI + exported PDFs in all 7 locales (check mixed Arabic+English cells, mirrored legends/axes, Devanagari shaping, 375 px overflow, keyboard focus).
- **CI & Regression:** Full Global CI/CD Gate + re-run Phase 1–3 DuckDB-WASM/export checks.
- **Success Metrics:** Numeric hallucination rate **`< 2%`** on 18-dataset eval suite; ≥40% fewer failed EDA runs on 15 messy test files; visual QA signed off for all 7 locales.
- **Rollback Point:** Git tag `v2.4-phase4-quality`.

#### Phase 4 Out of Scope
- Paid LLM-as-a-judge scoring on PR CI, user-uploaded translation packs, custom PPTX slide designer.

---

### Phase 5 — Opt-In Persistent Workspaces, Connectors, Monetization & Verified Trust Badges

- **Objective & User Value:** Monetize power users/teams while preserving default 2-hr ephemeral *"Analyze & Forget"* privacy: ship a self-serve workspace UI on the existing `/api/v1` Neon backend, add read-only connectors + external scheduled digests, launch the **anti-credit-burn Free/Pro/Team pricing wedge with PPP & zero penalty on errored AI queries**, and add embeddable **"Autolysis Verified EDA"** trust badges. Closes competitive gap #6 (*persistent workspaces & scheduled refreshes*) and pain point #1 (*punitive credit burn*).
- **Estimated Effort:** 4–6 weeks (feature-flagged).
- **Dependencies:** Phases 1–4 complete (`v2.4-phase4-quality`).
- **Paid / Cost Warnings:**
  - ⚠️ **Render Hosting:** Render free tier sleeps on inactivity — reliable scheduled digests require always-on hosting (e.g., Render Starter **~\$7+/mo**) or external cron triggers.
  - ⚠️ **Payment Gateways:** Stripe/Razorpay charge transaction fees; verify GST/tax compliance before enabling live checkout.
  - ⚠️ **E2B Cloud MicroVMs:** Reported **~\$150/mo base + hourly usage** — keep **strictly out of scope / gated behind paid revenue**.

#### Tasks

**Milestone 5.1 — Opt-In Persistent Workspace UI (on Existing `/api/v1` Schema)**
- [x] **P5.M1.T1** Build `/workspace` UI on existing `services/api_v1.py` endpoints  
  - *Goal:* Add `templates/workspace.html` (new) + `static/js/workspace.js` (new) wired to `GET/POST /api/v1/workspaces`, `POST /api/v1/workspaces/{id}/members`, `PATCH /api/v1/workspaces/{id}/retention`, `GET/POST/DELETE /api/v1/api-keys`, `POST /api/v1/reports/{job_id}/revoke`, `GET /api/v1/usage`, `GET /api/v1/audit-logs`, `DELETE /api/v1/account/data`. Keep **2-hr ephemeral "Analyze & Forget"** as default on `/`; persistence requires explicit workspace opt-in showing `retention_days` & `region`. Require typed confirmation for account deletion.
  - *Files:* `app.py`, `templates/workspace.html` (new), `static/js/workspace.js` (new), `templates/base.html`, `static/css/style.css`, `static/js/i18n.js`, `.github/workflows/python-app.yml`.
  - *Dependencies:* Existing `models/repositories.py` + `alembic upgrade head` on Neon. | *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* Users can create workspaces, manage RBAC (`viewer` gets `403` on writes), create/revoke API keys (secret shown once), view audit logs, revoke share links, and delete all account data.

**Milestone 5.2 — Anti-Credit-Burn Pricing Wedge, PPP & Zero-Error-Penalty Metering**
- [x] **P5.M2.T1** Update `PLAN_LIMITS` & enforce zero quota debit on errored AI queries  
  - *Goal:* Update `PLAN_LIMITS` in `models/repositories.py`: `free` (**"Local & Ephemeral"**, `\$0`: DuckDB-WASM SQL, daily Fast cap, 2-hr TTL, watermarked PDF, 7 locales); `pro` (`~\$9/mo` or `\$7/mo` ann.; India PPP `~₹499–₹699/mo`: persistent history, unbranded exports, multi-file joins, scheduled refreshes, **0 penalty on errored AI queries**); `team` (`~\$29–\$49/mo` flat 5 seats: shared workspace, RBAC/audit logs, read-only connectors, Vertex AI ZDR option). Only call `usage_repo.record_job_usage()` / chat metering on successful responses (never 5xx/timeouts/429/503/failed SQL). Keep checkout behind `BILLING_ENABLED=false` until approved.
  - *Files:* `models/repositories.py`, `jobs/job_queue.py`, `app.py`, `templates/pricing.html` (new), `tests/test_api_v1_pricing.py` (new).
  - *Dependencies:* Open Question #4. | *Agent:* main agent.
  - *Acceptance Criteria:* Simulated Gemini 503/timeout debits **0** quota; `/api/v1/usage` exposes `zero_error_penalty: true` and tier matrix accurately.

**Milestone 5.3 — Read-Only Connectors & External Scheduled Digests**
- [x] **P5.M3.T1** Add read-only connector package (`services/connectors/`) behind `ENABLE_CONNECTORS=false`  
  - *Goal:* Implement `base.py`, `postgres_ro.py`, `google_sheets.py`, `stripe_ro.py` (new). Enforce `SET TRANSACTION READ ONLY`, `10s` statement timeout, `MAX_ROWS=100_000`, SSRF denylist (block RFC1918, loopback, `169.254.169.254`), and encrypted credentials via `CONNECTOR_ENCRYPTION_KEY` (prefer existing packages/REST; get approval before adding `cryptography`).
  - *Files:* `services/connectors/` (new), `services/api_v1.py`, `models/repositories.py`, new Alembic migration (with `downgrade`), `tests/test_connectors.py` (new).
  - *Dependencies:* Dependency approval if adding `cryptography`. | *Agent:* main agent.
  - *Acceptance Criteria:* SSRF tests block private/metadata IPs; write SQL rejected; credentials never logged or returned.
- [x] **P5.M3.T2** Add external-trigger scheduled digest webhook  
  - *Goal:* Add `POST /api/v1/schedules/<schedule_id>/trigger` verified via HMAC signature + replay window + idempotency key (works with external cron/GitHub Actions; document Render free-tier sleep limitation requiring Starter `~\$7+/mo` for SLA digests). Deliver via `services/email_service.py` signed link.
  - *Files:* `services/api_v1.py`, `services/email_service.py`, `docs/scheduling.md` (new).
  - *Dependencies:* P5.M3.T1, hosting decision. | *Agent:* main agent.
  - *Acceptance Criteria:* Bad/expired HMAC returns `401`; retried webhook sends only 1 digest.

**Milestone 5.4 — Embeddable "Autolysis Verified EDA" Trust Badge**
- [x] **P5.M4.T1** Add signed audit receipt & embeddable SVG badge  
  - *Goal:* Add `GET /badge/<share_token>.svg` and `GET /receipt/<share_token>` (respecting `REPORT_SHARING_ENABLED` & revocation) listing rows analyzed, recipe hash, tests run, numeric verification rate, and **"0 raw rows sent to LLM"** (only when Fast/Local SQL mode ran). Add one-click Markdown/HTML embed snippet in results header.
  - *Files:* `app.py`, `services/badge.py` (new), `templates/receipt.html` (new), `templates/index.html`, `tests/test_badge.py` (new).
  - *Dependencies:* P4.M2.T1. | *Agent:* ui-ux-designer + main agent.
  - *Acceptance Criteria:* Revoked tokens return `404`; SVG XML-escapes all strings (no XSS); flag reflects true execution mode.

> **Paid-Tier-Only E2B Note:** Do **not** integrate E2B / server-side Python microVMs until paid Pro/Team MRR covers the reported **~\$150/mo base + hourly usage**. Use DuckDB-WASM (Phase 3) + optional Pyodide (Phase 3b) until then.

#### Phase 5 Security, Privacy & Render 512 MB Guardrails
- 2-hr ephemeral mode stays default; persistence is strictly opt-in.
- RBAC & API-key scopes enforced on every `/api/v1` and `/workspace` mutation.
- Connectors enforce SSRF denylist, `READ ONLY`, `statement_timeout`, encrypted tokens.
- Errored AI queries never consume quota.
- Alembic migrations include tested `downgrade` rollback; backup Neon branch first.
- Badges XML-escape dynamic text and invalidate on revocation.

#### Phase 5 Verification & Exit Criteria
- **Automated tests:** `tests/test_api_v1_pricing.py` (new), `tests/test_connectors.py` (new), `tests/test_badge.py` (new).
- **Manual / E2E checks:** Create workspace → test `viewer` 403 → create/revoke API key → trigger digest webhook twice (idempotent) → revoke report → confirm `/badge/<token>.svg` returns `404` → delete account data.
- **CI & Migrations:** Full Global CI/CD Gate + `alembic upgrade head` / `downgrade -1` dry-run on Neon branch.
- **Success Metrics:** Opt-in workspace flow end-to-end; 0 quota debits on errored queries; 100% SSRF/revocation tests green; pricing verified against live vendor checkout pages.
- **Rollback Point:** Git tag `v2.5-phase5-saas`.

#### Phase 5 Out of Scope
- E2B/server-side Python sandboxes, white-label embedded BI API, SOC 2 audit, SSO/SAML/SCIM.

---

## 6. Risk Register

| Risk | Likelihood | Impact | Mitigation |
| :--- | :--- | :--- | :--- |
| Free-tier Gemini training contradiction | High (until audited) | Critical | P1.M1.T1 audits Paid Tier billing / enables Vertex AI before marketing privacy claims. |
| Render 512 MB RAM OOM crashes | High | High | Single-process default (`JOB_QUEUE_MODE=thread`), `MAX_CONCURRENT_JOBS=1`, `n_jobs=1`, chunked KMeans, client-side PDF, `bench_rss.py` gate. |
| Foundation-model bundling (ChatGPT/Claude) | High | High | Differentiate on zero-leakage verifiable Fast/DuckDB-WASM, messy preflight, 7-lang Arabic RTL, PPP pricing. |
| Mobile RAM/bandwidth on DuckDB-WASM | Medium | Medium | Lazy-load single-threaded WASM on opt-in only; check `deviceMemory`/`saveData`; keep Fast mode default. |
| LLM numeric hallucinations | Medium | High | `numeric_verifier.py` post-check + max 1 retry + 18-dataset eval (`<2%` threshold). |
| COOP/COEP breaking Firebase popups | Medium | High | `signInWithRedirect` (Phase 2) + single-threaded DuckDB-WASM (no COOP/COEP needed). |
| B2C one-and-done churn | Medium | Medium | Reproducible recipes (Phase 2) + opt-in workspaces/connectors/digests (Phase 5). |
| Legal liability on "zero-retention" wording | Low–Medium | Critical | Align `privacy.html` with `/tmp`, Redis 10 MB queue, 2-hr TTL, and vendor policies. |
| Solo-builder sprawl / premature bills | High | High | Strict Out-of-Scope per phase; defer Pyodide (3b) & E2B (`~\$150/mo+`). |

---

## 7. Decision & Change Log

| Date | Change / Decision | Rationale |
| :--- | :--- | :--- |
| 2026-12-28 | Created 5-phase `plan.md` grounded in `autolysis_competitive_research.md` and real repo audit. | Align roadmap to real paths/routes, Render 512 MB RAM, and competitive gaps. |
| 2026-12-28 | Client-side `Plotly.toImage()` + `jsPDF` over Kaleido v1/Chromium. | Avoids 150–300 MB+ server RAM spikes & OOMs on Render 512 MB. |
| 2026-12-28 | Single-threaded DuckDB-WASM over server Python agent / E2B. | Exact SQL Q&A with 0 server RCE, 0 server RAM, 0 raw rows sent, \$0 extra infra. |
| 2026-12-28 | Firebase `signInWithRedirect` over `signInWithPopup`. | Safe if COOP/COEP headers are later enabled for threaded WASM. |
| 2026-12-28 | Flagged dual-process `docker-entrypoint.sh` & `top_anomalies` in `summary_context`. | Real baseline findings; prevents OOMs and future raw-row leakage. |
| 2026-12-29 | QA/security hardening pass (`CRIT-01/02`, `HIGH-01..05/07..09`, `MED-01..04/06..08/11/12`, `LOW-01`), 28 missing i18n keys filled (209 total), Razorpay selected (`BILLING_ENABLED=false`). | `183 passed` with 0 warnings; remaining deferred items listed honestly in final report. |
