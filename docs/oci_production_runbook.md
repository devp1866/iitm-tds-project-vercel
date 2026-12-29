# Autolysis v3 — OCI / High-RAM Production Launch Runbook

This runbook migrates Autolysis from the **\$0 Render 512 MB free-tier portfolio** deployment to a production **Oracle Cloud Infrastructure (OCI)** VM (or any 2–4 GB+ RAM Docker host) via **environment-variable swaps and Alembic migrations — zero code rewrites required.**

---

## 1. Environment-Variable Swap Table

| Env Var | Render Free (Portfolio) | OCI / Production Launch |
| :--- | :--- | :--- |
| `GEMINI_BACKEND` | `aistudio` | `aistudio` (Paid Tier) or `vertex` |
| `GEMINI_PAID_TIER` | `false` | `true` *(updates `/privacy`, `/receipt`, `/badge`, `/api/payload`)* |
| `GOOGLE_CLOUD_PROJECT` / `LOCATION` | *(blank)* / `global` | `<gcp-project>` / `<region>` *(Vertex AI only)* |
| `JOB_QUEUE_MODE` | `thread` | `redis` |
| `GUNICORN_WORKERS` / `GUNICORN_THREADS` | `1` / `4` | `2` / `4` *(scale with VM RAM)* |
| `MAX_CONCURRENT_JOBS` | `1` | `2–4` |
| `ENABLE_PERSISTENT_STORAGE` | `false` | `true` |
| `STORAGE_BUCKET` / `ENDPOINT_URL` / `REGION` | *(blank)* | Cloudflare R2 or OCI Object Storage S3 endpoint |
| `STORAGE_ACCESS_KEY_ID` / `SECRET_ACCESS_KEY` | *(blank)* | Bucket-scoped keys *(secret manager)* |
| `EMAIL_PROVIDER` | `web3forms` | `resend` or `brevo` |
| `RESEND_API_KEY` / `BREVO_API_KEY` / `EMAIL_FROM` | *(blank)* | Verified sender + API key |
| `SCHEDULE_WEBHOOK_SECRET` | *(blank)* | `>= 32` random chars |
| `ENABLE_CONNECTORS` / `CONNECTOR_ENCRYPTION_KEY` | `false` / *(blank)* | `true` / Fernet key *(requires `cryptography` approved)* |
| `BILLING_ENABLED` / `RAZORPAY_*` | `false` / *(blank)* | `true` / live secrets *(after KYC + GST check)* |
| `SITE_URL` | `https://autolysis.onrender.com` | `https://<your-custom-domain>` |
| `FIREBASE_WEB_AUTH_DOMAIN` | `<proj>.firebaseapp.com` | `<your-custom-domain>` *(paired with `/__/auth/*` proxy)* |
| `COOKIE_SECURE` / `FLASK_DEBUG` / `REQUIRE_AUTH` | `true` / `false` / `true` | `true` / `false` / `true` |
| `METRICS_TOKEN` / `SENTRY_DSN` | Generated / optional | Rotated + configured |

---

## 2. Database Migration & Backup/Restore Drill

1. **Create a Neon branch or Postgres snapshot** *before* migrating:
   - `pg_dump "$DATABASE_URL_UNPOOLED" -Fc -f autolysis_pre_v3.dump`
2. **Dry-run reversible Alembic migrations** (revisions `0001` → `0005`):
   - `alembic upgrade head`
   - `alembic downgrade -1 && alembic upgrade head` *(confirm rollback path on staging branch first!)*
3. **Verify restore drill** at least once before accepting payments:
   - `pg_restore --clean --no-owner -d "$STAGING_DB_URL" autolysis_pre_v3.dump`

---

## 3. Caddy TLS + Firebase `/__/auth/*` Proxy (`./Caddyfile`)

See [firebase_auth_proxy.md](file:///c:/PERSONAL/Projects/Machine%20Learning/iitm-tds-project-vercel/docs/firebase_auth_proxy.md) for full Nginx/Cloudflare/Caddy steps:
```caddyfile
analytics.example.com {
    handle /__/auth/* {
        reverse_proxy https://<PROJECT_ID>.firebaseapp.com {
            header_up Host <PROJECT_ID>.firebaseapp.com
        }
    }
    handle {
        reverse_proxy web:8000
    }
}
```

---

## 4. Launch & Rollback Steps

1. Validate config: `docker compose -f docker-compose.prod.yml config`
2. Build & start: `docker compose -f docker-compose.prod.yml --env-file .env.prod up -d --build`
3. Run smoke checks:
   - `GET /health` → `200 ok`
   - `GET /privacy` → shows Paid Tier / Vertex zero-training notice (no free-tier warning!)
   - Run `python evals/run_eval.py --live` (`< 2%` hallucination target)
   - Send Razorpay **test-mode** webhook twice → 1st grants credits, 2nd returns `duplicate`; simulate errored job → net `0` credit change
   - Test Google `signInWithRedirect` in Chrome/Safari/Firefox Incognito
4. **Zero-downtime rollback:** Re-tag previous image + `git checkout v3.4-phase4-monetization-oci` + `docker compose -f docker-compose.prod.yml up -d --no-build`. Run `alembic downgrade <prev_rev>` only if schema incompatibility exists.

---

## 5. Dependency Hygiene Proposal (Awaiting Founder Approval)

No edits were made to `requirements.txt` automatically (Rule 12). Recommended before final OCI launch:
- Split `pytest>=8.0.0` into `requirements-dev.txt` (update CI to install both).
- Audit/remove `langchain*` packages if `ENABLE_AGENT_MODE` remains `false` (saves Docker image size and CVE surface).

---

## 6. Legal & Compliance Pre-Launch Checklist
- [ ] Google Cloud Billing alert (`$5–$10/mo`) active before flipping `GEMINI_PAID_TIER=true` / `vertex`.
- [ ] Counsel review completed for [dpdp_notice_draft.md](file:///c:/PERSONAL/Projects/Machine%20Learning/iitm-tds-project-vercel/docs/dpdp_notice_draft.md) (EN + HI) + Grievance Officer name/monitored email published.
- [ ] Razorpay KYC approved + official domestic/international fees & GST invoicing confirmed before `BILLING_ENABLED=true`.
- [ ] Live `evals/run_eval.py --live` committed to `evals/results/latest_public_summary.json` so `/about#benchmark` shows measured accuracy.
