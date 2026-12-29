#!/bin/sh
set -eu

# Web and worker share only the container's short-lived /tmp files.
# Default to single-process thread mode on 512 MB instances (Render free tier)
# to avoid duplicating Python/Polars/sklearn RSS. On OCI / >= 1 GB RAM VMs,
# set JOB_QUEUE_MODE=redis, GUNICORN_WORKERS=2..4, and GUNICORN_THREADS=4.
if [ "${JOB_QUEUE_MODE:-thread}" != "thread" ] && [ -n "${UPSTASH_REDIS_TCP_URL:-}" ]; then
  python -m jobs.worker &
fi

WORKERS="${GUNICORN_WORKERS:-1}"
THREADS="${GUNICORN_THREADS:-4}"
TIMEOUT="${GUNICORN_TIMEOUT:-300}"

exec gunicorn \
  --bind "0.0.0.0:${PORT:-8000}" \
  --workers "${WORKERS}" \
  --threads "${THREADS}" \
  --timeout "${TIMEOUT}" \
  --preload \
  app:app
