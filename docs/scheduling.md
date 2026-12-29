# External Scheduled Digests (Phase 5)

Autolysis supports triggering scheduled report digests from an external scheduler (GitHub Actions cron, Render Cron Job, or Upstash QStash) via:

```
POST /api/v1/schedules/<schedule_id>/trigger
```

## Hosting Limitation (Render Free Tier)
- Render's free tier sleeps after inactivity. Cold starts can delay or drop tight SLA cron runs.
- For reliable scheduled digests, upgrade to an always-on instance (e.g., Render Starter ~\$7+/mo) or configure retry/timeout (`>= 60s`) in your external cron caller.

## Required Headers & Signature
Set `SCHEDULE_WEBHOOK_SECRET` in Render env vars (at least 32 random chars).

| Header | Description |
| :--- | :--- |
| `X-Autolysis-Timestamp` | Unix epoch seconds (must be within **±300s** replay window) |
| `X-Autolysis-Signature` | `sha256=<HMAC-SHA256(secret, "{timestamp}.{raw_body}")>` |
| `X-Autolysis-Idempotency-Key` | Unique delivery ID (retries with same key send **only 1** digest) |

## Delivery & Idempotency
- **Pluggable email transport (`EMAIL_PROVIDER`):**
  - `web3forms` *(default on free portfolio deploys)* — routes to the site owner's configured Web3Forms inbox (not arbitrary `recipient_email`).
  - `resend` — direct HTTPS REST (`RESEND_API_KEY`, `EMAIL_FROM`).
  - `brevo` — direct HTTPS REST (`BREVO_API_KEY`, `EMAIL_FROM`).
- **Persistent idempotency (`autolysis_schedule_deliveries`):** Claims an atomic `in_flight` lease in Postgres (fallback: Redis `SET NX EX 86400`, then bounded in-memory dict for unit tests). Failed sends release the lease so legitimate retries succeed; successful sends mark `status='sent'` for 24 hours.

## Example Body
```json
{
  "recipient_email": "team@example.com",
  "report_title": "Weekly SaaS Digest",
  "summary": "Revenue grew 12% WoW; 2 anomalies flagged."
}
```
