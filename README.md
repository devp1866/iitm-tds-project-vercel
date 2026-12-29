# Autolysis v2 | Intelligent Data Analysis Platform

**Deployment:** Render Docker web service (`render.yaml` + `Dockerfile`)

**Autolysis** is an AI-powered automated data analysis platform. Upload CSV, TSV, JSON, Parquet, or Excel (`.xlsx`) datasets and get instant interactive Plotly charts, ML anomaly detection, statistical insights, AI-narrated reports, and streaming chat with your data.

- **Guest Demo Access**: Unsigned visitors can run the bundled Demo CSV (`POST /submit/demo`); custom uploads require verified Firebase email/password authentication when `REQUIRE_AUTH=true`.
- **Database & State**: When Neon Postgres is configured, `DATABASE_URL` powers pooled runtime queries and `DATABASE_URL_UNPOOLED` runs Alembic schema migrations (`alembic upgrade head`). Raw uploaded datasets are never stored in Postgres.
- **Redis Queue**: With `UPSTASH_REDIS_TCP_URL` configured, uploads up to `MAX_QUEUED_UPLOAD_MB` use the background worker queue in `docker-entrypoint.sh` with a local thread fallback for larger uploads.

## ✨ Features

| Feature | Details |
|---|---|
| **Multi-Format Upload** | CSV, TSV, JSON, Parquet, and XLSX (up to 50 MB) with messy spreadsheet preflight fixes |
| **Interactive Plotly Charts** | Zoomable, hoverable, PNG-exportable charts with Arabic RTL mirroring and `hi-IN` formatting |
| **AI Report & Verifier** | Gemini aggregate-only narrative with deterministic numeric claim post-check (max 1 retry) |
| **Fast Chat & Local SQL** | Streaming aggregate-only Fast mode + lazy single-threaded DuckDB-WASM SQL & 2–3 file joins |
| **Rich Exports & Recipes** | Client-side PDF with charts (jsPDF + Plotly), standalone HTML, `.py`/`.ipynb`/`.sql` recipes, cleaned CSV |
| **Trust & Audit** | `GET /api/payload/<job_id>` JSON inspector, `/receipt/<token>`, and XML-escaped `/badge/<token>.svg` |
| **ML Anomaly Detection** | Isolation Forest with auto-contamination rate |
| **Smart Clustering** | KMeans with elbow method to auto-select optimal k |
| **Column Deep Dive** | Click any column for AI insights + focused charts |
| **Async Processing** | Non-blocking analysis with real-time progress stages (single-process thread default on 512 MB) |
| **Opt-In Workspaces** | Ephemeral 2-hour default on `/`; opt-in persistent `/workspace` with RBAC, API keys & audit logs |
| **Pricing & Zero Error Burn** | `/pricing` with Monthly/Annual/India PPP (`BILLING_ENABLED=false`; Razorpay selected for future checkout) |
| **7 Languages + RTL** | `en`, `es`, `hi`, `fr`, `de`, `pt`, `ar` with 100% key parity |
| **Working Contact Form** | Web3Forms powered email delivery |

## 🔒 Data Privacy & Limits

This application handles data securely and efficiently:
- **Fast mode privacy:** Raw dataset rows are not sent to the LLM. The system pre-computes statistical aggregates locally and sends only metadata summaries to Gemini. Agent mode is an explicit opt-in and uses the uploaded DataFrame to answer exact questions.
- **File Size Limits:** Uploads are strictly limited to **50MB** to ensure snappy processing and prevent server memory exhaustion.
- **Processing Time:** Analysis completes entirely asynchronously in the background. Most 50MB files finish within 15–45 seconds.
- **Data Retention:** Temporary files are stored in `/tmp` and discarded after the session ends.

## 🛠️ Setup

### Prerequisites
- Python 3.10+
- Git

### Installation

```bash
git clone https://github.com/devp1866/iitm-tds-project-vercel.git
cd iitm-tds-project-vercel

python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Environment Variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_API_KEY` | ✅ | Google Gemini API key |
| `WEB3FORMS_KEY` | ✅ | From [web3forms.com](https://web3forms.com) (free) |
| `FIREBASE_CREDENTIALS_PATH` | Production | Firebase Admin service-account path for ID-token verification |
| `UPSTASH_REDIS_URL` | ⚠️ Optional | Upstash REST URL for LLM caching |
| `UPSTASH_REDIS_TCP_URL` | ⚠️ Optional | Upstash `rediss://` URL for persistent rate limits |
| `UPSTASH_REDIS_TOKEN` | ⚠️ Optional | Upstash token |
| `SECRET_KEY` | ✅ | Random string for Flask security |
| `ENABLE_AGENT_MODE` | ⚠️ Optional | Keep `false` unless LangChain runs in an isolated worker |
| `BILLING_ENABLED` | ⚠️ Optional | Keep `false` until live Razorpay KYC & checkout are enabled |
| `ENABLE_CONNECTORS` | ⚠️ Optional | Keep `false` until `cryptography` is approved and `CONNECTOR_ENCRYPTION_KEY` is set |
| `REQUIRE_AUTH` | Production | Set `true` to require Firebase email/password authentication |
| `FIREBASE_WEB_*` | Production | Public Firebase Web App configuration used by the browser |
| `TRANSIENT_TTL_SECONDS` | ⚠️ Optional | Lifetime of temporary jobs/results; default 2 hours |

> **Without Firebase**: Local development uses an in-memory transient store. Production authentication requires Firebase Admin credentials.
> **Without Upstash**: Rate limits and the LLM cache use local memory.
> **Agent mode** executes generated Python and is disabled by default for production safety.

### Firebase Authentication setup

1. Open Firebase Console → Authentication → Sign-in method.
2. Enable **Email/Password** and (optionally) **Google**.
3. Create a Firebase Web App and copy its public configuration into the
   `FIREBASE_WEB_API_KEY`, `FIREBASE_WEB_AUTH_DOMAIN`,
   `FIREBASE_WEB_PROJECT_ID`, and `FIREBASE_WEB_APP_ID` variables.
4. Add your Render domain (e.g. `autolysis.onrender.com`) and `localhost` under
   Firebase Console → Authentication → Settings → **Authorized domains**.
5. Google OAuth uses **`signInWithRedirect` + `getRedirectResult()`** (safe for
   future COOP/COEP headers). Note: on modern browsers with third-party storage
   partitioning, cross-origin `signInWithRedirect` between `*.onrender.com` and
   `*.firebaseapp.com` may return `null` unless you configure a custom domain or
   reverse-proxy `/__/auth/*` to your Firebase `authDomain`.
6. Set `REQUIRE_AUTH=true` in Render after verifying the login flow.
7. Configure the Firebase Admin service-account JSON as
   `FIREBASE_CREDENTIALS_BASE64` for server-side token verification.

### Firebase Admin setup

1. Go to [Firebase Console](https://console.firebase.google.com)
2. Create a project → Enable Firestore Database
3. Project Settings → Service Accounts → Generate new private key
4. Save JSON as `firebase-credentials.json` in the local project root, or
   encode it as `FIREBASE_CREDENTIALS_BASE64` in Render.
5. Never commit the credential file; `.gitignore` excludes it.

### Running Locally

```bash
python app.py
```

App runs at `http://127.0.0.1:5000`

## 🏗️ Architecture

```
autolysis/
├── app.py                   # Flask routes only
├── services/
│   ├── analysis.py          # CSV reading, IQR outliers, Isolation Forest, KMeans
│   ├── visualizations.py    # Plotly chart generation (smart auto-selection)
│   ├── llm.py               # Gemini Flash-Lite — story, chat, column analysis
│   └── email_service.py     # Web3Forms contact form
├── models/
│   └── db.py                # TTL-bound Redis/in-memory transient state
├── jobs/
│   └── job_queue.py         # Redis worker queue with local thread fallback
├── static/
│   ├── css/style.css        # Full design system (Peach/Sky/Mint palette)
│   └── js/
│       ├── app.js           # Upload, polling, result rendering
│       ├── charts.js        # Plotly rendering + column modal
│       └── chat.js          # AI chat drawer
├── templates/
│   ├── base.html            # Shared layout
│   ├── index.html           # Main app
│   ├── report.html          # Public share link view
│   └── about.html           # About + contact
└── tests/                    # Analysis, cleaning, persistence, and LLM tests
```

## 🧪 Tests

```bash
python -m pytest tests/ -v
```

## 🚀 Deploy to Render

1. Push `main` to GitHub (ensure `.env` and `firebase-credentials.json` stay untracked).
2. Run database migrations once against Neon: `python -m alembic upgrade head` (`DATABASE_URL_UNPOOLED`).
3. Create a **Blueprint** or **Docker Web Service** in [Render](https://render.com) using `render.yaml` / `Dockerfile`.
4. Set required secrets (`GOOGLE_API_KEY`, `DATABASE_URL`, `DATABASE_URL_UNPOOLED`, `UPSTASH_REDIS_*`, `FIREBASE_*`, `SITE_URL`, `WEB3FORMS_KEY`) and authorize your Render domain in Firebase Authentication → Authorized domains.

## 👨‍💻 Developer

**DEVKUMAR PATEL** — Junior Data Scientist · Web Developer · AI Enthusiast

[Portfolio](https://devkumarpatel.vercel.app/) · [GitHub](https://github.com/devp1866)
