# Autolysis — Startup Readiness Roadmap

> **Status:** Phase 1 & Phase 2 complete (multi-format incl. XLSX sheets, segment comparisons, i18n/RTL, observability, WCAG, E2E/load tests). Phase 3 foundation implemented (Alembic migrations, repositories, storage abstraction, RBAC workspaces, API keys, usage quotas, audit logs, `/api/v1` + OpenAPI).
> **Prepared:** 2026-11-03 | **Updated:** 2026-11-28
> **Next action:** Connect live Neon Postgres (`DATABASE_URL_UNPOOLED` + `alembic upgrade head`), S3/Neon Object Storage bucket, and Stripe billing webhooks when launching paid tiers.

## 1. Product direction

Autolysis should become a trustworthy, privacy-first data analysis product for
international users. The immediate goal is a reliable authenticated beta, not
an all-in-one SaaS platform.

The current product already includes:

- CSV upload and Polars-based analysis
- Interactive Plotly charts
- Outlier, anomaly, and clustering analysis
- Gemini-generated reports and streaming chat
- PDF export
- Optional cleaning
- Public report links
- Render deployment and automated tests

The next implementation should improve reliability, identity, privacy,
security, accessibility, and international usability while keeping the
operating cost close to zero.

## 2. Confirmed scope decisions

### Implement now

- Email/password authentication only
- Firebase Authentication for identity, using its no-cost email/password tier
  where eligible (Firebase currently lists 50,000 monthly active users for
  other Authentication services on the Spark plan)
- User ownership and tenant isolation for jobs and transient results
- Durable analysis execution through a queue and separate worker process
- Job retries, timeouts, cancellation, idempotency, and recovery handling
- Security hardening and privacy controls
- Structured, evidence-based AI responses
- Better onboarding, accessibility, localization foundations, and UX
- Monitoring, health checks, structured logs, and operational metrics
- Automated backend, frontend, security, and load-test coverage

### Explicitly defer

- Google sign-in
- GitHub sign-in
- Dataset, cleaned-file, report, and PDF persistence
- Object storage
- PostgreSQL application database
- Monetization, Stripe, plans, invoices, and billing
- Public developer platform
- API keys, webhooks, SDKs, and API billing
- Enterprise SSO/SAML, SCIM, private deployment, and customer-managed keys
- Advanced integrations such as Slack, Teams, Google Drive, and Zapier

### Privacy boundary for the current phase

Authentication necessarily stores an account identity in Firebase Auth. Apart
from that identity and short-lived operational state required to process a
request, the application must not retain uploaded datasets or generated
content.

Transient analysis data must have a defined TTL and be removed when the job is
complete, cancelled, expired, or fails. Public sharing should be disabled or
made explicitly ephemeral until persistent report storage is approved.

## 3. Database recommendation

### Recommendation: Neon Postgres later

When application persistence is approved, use **Neon Postgres** as the primary
database. It is the best fit for the planned architecture because it provides:

- Real PostgreSQL with a portable connection string
- A permanent free tier suitable for development and a low-traffic beta
- Scale-to-zero for low usage
- Database branching for development and migrations
- A straightforward upgrade path without changing the application data model
- Compatibility with SQLAlchemy, Alembic, psycopg, and standard tooling

According to Neon’s current official pricing information, the Free plan
includes 1 GB PostgreSQL storage per project, 100 compute-hours per month,
scale-to-zero, and no credit card requirement. Free limits are still not an
availability guarantee, so production uptime should not depend on the free
tier forever.

### Why not choose Supabase as the primary database now?

Supabase is a good alternative and may be preferable later if the product
wants its database, storage, realtime, and auth in one platform. However, the
current decision is to use Firebase Auth, and Supabase Free projects have a
500 MB database allowance and may pause after a period of inactivity. Using
Neon for Postgres and Firebase Auth for identity keeps each responsibility
clear and avoids a forced auth migration.

### Database migration design

Do not add Neon during Phase 1. Prepare interfaces so that the current
in-memory/transient implementation can later be replaced by repositories:

```text
Auth provider       → Firebase Auth
Job repository      → transient Redis now, Postgres metadata later
Report repository   → disabled/ephemeral now, Postgres later
File repository     → no persistence now, object storage later
```

When persistence is approved, the intended long-term architecture is:

```text
Neon Postgres       → users, workspaces, jobs, reports, usage, audit events
Object storage      → original files, cleaned files, PDFs, large chart data
Redis               → queue, locks, rate limits, short-lived cache
Firebase Auth       → email/password identity and token verification
```

## 4. Target architecture for the next stages

```text
Browser
  │ HTTPS + Firebase ID token
  ▼
Flask web service
  │ validates identity, ownership, input, and limits
  ├── Redis queue with TTL and job locks
  ├── transient job/result state
  └── dedicated analysis worker
        ├── Polars + ML analysis
        ├── Gemini calls with cost controls
        └── automatic cleanup
```

The worker must not depend on a Flask request thread. A web process restart
must not leave a job permanently stuck, and a duplicate delivery must not
duplicate expensive Gemini work.

## 5. Three-phase implementation pipeline

## Phase 1 — Secure authenticated production beta

**Objective:** Make the existing application safe and reliable for real beta
users without retaining their datasets or reports.

### 1. Identity and access

- Add Firebase Auth email/password registration, login, logout, and password
  reset.
- Verify Firebase ID tokens on every protected API endpoint.
- Add a Flask authentication middleware/decorator.
- Add the authenticated user ID to every job and transient result.
- Reject access when the authenticated user does not own the job.
- Keep public report URLs disabled, or make them short-lived and revocable.
- Do not add Google or GitHub providers yet.

Firebase Auth setup requires enabling **Email/Password** in the Firebase
console and adding the Firebase Web App configuration values to the Render
environment. The Admin SDK service-account value is used only server-side for
ID-token verification; it must never be sent to the browser.

### 2. Durable processing without content persistence

- Replace the in-process daemon thread with a queue-backed worker.
- Use Redis for queue messages, locks, progress, and short-lived job state.
- Apply explicit TTLs to all transient job state.
- Add retry with exponential backoff for recoverable failures.
- Add a maximum runtime and a terminal timeout state.
- Add cancellation support.
- Add idempotency keys so retries do not create duplicate analysis work.
- Ensure uploaded temporary files are deleted in every terminal path.
- Keep the worker and web process separately deployable.

Because object storage is intentionally deferred, Phase 1 queues only bounded
uploads through TTL-bound Redis payloads. Larger uploads use the local
worker-thread fallback; Phase 3 object storage is required before claiming
durable cross-process processing for arbitrarily large files.

### 3. Privacy and security baseline

- Add a privacy notice explaining what is sent to Gemini and what is deleted.
- Add a terms-of-service page and a data deletion action for transient jobs.
- Add CSRF protection for browser form endpoints.
- Add secure cookie settings where cookies are used.
- Add a restrictive Content Security Policy compatible with the required CDNs.
- Add HSTS in production behind HTTPS.
- Validate file extension, MIME type, size, CSV structure, encoding, and row
  limits.
- Add CSV formula-injection protection to downloadable CSV output.
- Keep LangChain execution disabled unless it runs in an isolated worker.
- Add prompt-injection boundaries around dataset values and user content.

### 4. Cost and reliability controls

- Avoid an LLM call when deterministic statistics are sufficient.
- Enforce per-user daily and hourly analysis/chat limits.
- Record token usage and estimated cost in transient operational metrics.
- Cache only non-sensitive, short-lived computations where safe.
- Add graceful fallback when Gemini, Firebase Auth, Redis, or the worker is
  unavailable.

### 5. Phase 1 acceptance criteria

- A user can register, log in, reset a password, and log out.
- Unauthenticated requests cannot access analysis APIs.
- User A cannot read or cancel User B’s job.
- A worker restart recovers queued jobs or marks them retryable.
- A failed job reaches a visible terminal error state.
- No uploaded dataset or generated report remains after the configured TTL.
- Duplicate delivery does not trigger duplicate processing.
- Rate limits and cost controls are enforced per user.
- Backend and end-to-end authentication tests pass.

## Phase 2 — International beta quality

**Objective:** Make the product understandable, accessible, and dependable
for users across regions and industries, still without introducing permanent
dataset/report storage.

### Product and UX

- Add a guided first-use flow with a sample dataset.
- Add schema preview before analysis.
- Add a cleaning preview with before/after counts and reversible options.
- Add a visible methodology and limitations section to every report.
- Add evidence links for AI insights: metric, column, rows analyzed, and
  missing-value treatment.
- Use structured AI output with schema validation before rendering.
- Add “show calculation”, regenerate, and useful/not-useful feedback actions.
- Improve report loading, empty states, retries, cancellation, and offline
  network recovery.

### Internationalization and accessibility

- Move all UI text into translation keys.
- Add locale-aware date, number, percentage, and currency formatting.
- Support Unicode filenames and column names end-to-end.
- Start with English and add Spanish, Hindi, French, German, and Portuguese
  after the translation structure is stable.
- Prepare right-to-left layout support for Arabic.
- Target WCAG 2.2 AA: keyboard navigation, focus states, contrast, labels,
  screen-reader announcements, and reduced-motion support.
- Make charts color-blind friendly and provide text alternatives.

### File and analysis improvements

- Add XLSX, JSON, TSV, and Parquet support after testing memory limits.
- Add delimiter detection, sheet selection, type corrections, duplicate-column
  handling, and malformed-row reports.
- Add missing-value heatmaps, segment comparisons, trend analysis, and better
  anomaly explanations.
- Add downloadable cleaned data only as a direct response, without retention.

### Operations and quality

- Add Sentry or an equivalent error tracker.
- Add OpenTelemetry-compatible request and job tracing.
- Add dashboards for latency, failure rate, queue depth, memory, and LLM cost.
- Add Playwright flows for upload, analysis, chat, mobile, and failure states.
- Add load tests for concurrent jobs and 50 MB uploads.
- Add dependency, secret, SAST, and container vulnerability scanning.

### Phase 2 acceptance criteria

- A first-time user can complete analysis without documentation.
- Core flows pass on mobile and desktop.
- The UI supports locale-aware formatting and translation keys.
- AI findings display supporting evidence or clearly identify limitations.
- WCAG 2.2 AA checks cover the primary flows.
- Observability can identify a failed job and its root cause.

## Phase 3 — Persistent SaaS foundation and future growth

**Objective:** Add persistence and commercial/platform capabilities only after
the privacy model, beta behavior, and product-market direction are validated.

### Persistence, approved later

- Introduce Neon Postgres through repository interfaces and Alembic migrations.
- Store users’ workspaces, job metadata, report metadata, usage, permissions,
  and audit events.
- Add object storage for uploaded datasets, cleaned datasets, PDFs, and large
  chart assets.
- Add signed URLs, retention policies, deletion workflows, backups, and
  restore testing.
- Add explicit customer-controlled data retention and region selection.

### Collaboration and enterprise

- Add teams, workspaces, invitations, roles, and ownership transfer.
- Add private, link-shared, password-protected, expiring, and revocable
  reports.
- Add comments, version history, activity logs, and report collaboration.
- Add Google sign-in and GitHub sign-in if users request them.
- Add enterprise SSO/SAML, SCIM, audit exports, and private deployments later.

### Developer platform

- Add versioned REST endpoints only after the data model is stable.
- Add API keys, scopes, quotas, webhooks, OpenAPI documentation, and SDKs.
- Add integrations for Slack, Teams, Google Drive, Notion, Zapier, and
  notebooks.

### Monetization

- Add Stripe only after usage data identifies a sustainable pricing model.
- Possible future tiers: Free, Pro, Team, and Enterprise.
- Add quotas, usage dashboard, invoices, payment failure handling, and
  cancellation flows.

### Phase 3 acceptance criteria

- Data migrations are reversible and tested on a staging database.
- Large files are stored outside the database.
- Every resource has an ownership and retention policy.
- Deletion requests remove database rows, files, caches, and derived outputs.
- Enterprise and developer features do not weaken tenant isolation.

## 6. Recommended first implementation slice

Phase 1 should start with these small, reviewable increments:

1. Define the authentication contract and protected-route matrix.
2. Add Firebase Auth token verification and a local development auth bypass
   that is disabled by default.
3. Add user ownership fields to transient job state.
4. Introduce queue and worker interfaces behind the existing `submit_job` API.
5. Add Redis TTLs, retry states, locks, cancellation, and idempotency.
6. Add privacy/security middleware and remove or expire public report access.
7. Add integration tests for authentication, ownership, worker recovery, and
   cleanup.
8. Deploy the worker and web service separately on a staging environment.

Each increment should preserve the current analysis functions and keep the
existing 19-test suite green.

## 7. Important product principle

Do not optimize for a large feature list before proving the core promise:

> Upload a dataset, receive a trustworthy analysis quickly, understand the
> evidence, and know exactly what happens to the data afterward.

That promise, implemented reliably and transparently, is the foundation for
international users, future persistence, monetization, integrations, and
enterprise sales.

## 8. References checked

- [Neon pricing and Free plan](https://neon.com/pricing)
- [Neon Free plan limits](https://neon.com/faqs/free-plan-limits-and-quotas)
- [Supabase pricing](https://supabase.com/pricing)
- [Supabase free-project pausing](https://supabase.com/docs/guides/platform/free-project-pausing)
- [Firebase Authentication](https://firebase.google.com/docs/auth)
- [Firebase pricing](https://firebase.google.com/pricing/)
