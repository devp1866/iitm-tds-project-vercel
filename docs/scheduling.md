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

## Delivery & Idempotency Note (Beta)
- Until a dedicated transactional email provider (e.g., Resend/SES) is wired, this webhook uses the existing Web3Forms contact transport (which sends to the site owner's configured inbox rather than directly to arbitrary `recipient_email` addresses).
- The idempotency cache is bounded (`10,000` keys, 24h TTL) in process memory and records keys only after delivery succeeds (so transient send failures can be retried safely). Persist deliveries in Postgres before relying on multi-worker or restart-proof SLA deduplication.

## Example Body
```json
{
  "recipient_email": "team@example.com",
  "report_title": "Weekly SaaS Digest",
  "summary": "Revenue grew 12% WoW; 2 anomalies flagged."
}
```
