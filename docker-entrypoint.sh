#!/bin/sh
set -eu

# Web and worker share only the container's short-lived /tmp files.
# Default to single-process thread mode on 512 MB instances (Render free tier)
# to avoid duplicating Python/Polars/sklearn RSS. Set JOB_QUEUE_MODE=auto or
# redis only on instances with >= 1 GB RAM.
if [ "${JOB_QUEUE_MODE:-thread}" != "thread" ] && [ -n "${UPSTASH_REDIS_TCP_URL:-}" ]; then
  python -m jobs.worker &
fi

exec gunicorn --bind "0.0.0.0:${PORT:-8000}" --workers 1 --threads 4 --timeout 300 --preload app:app
