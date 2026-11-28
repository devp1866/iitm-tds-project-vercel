#!/bin/sh
set -eu

# Web and worker share only the container's short-lived /tmp files. Redis
# carries the queue and TTL-bound upload payloads for small queued uploads.
if [ "${JOB_QUEUE_MODE:-auto}" != "thread" ] && [ -n "${UPSTASH_REDIS_TCP_URL:-}" ]; then
  python -m jobs.worker &
fi

exec gunicorn --bind "0.0.0.0:${PORT:-8000}" --workers 1 --threads 4 --timeout 300 --preload app:app
