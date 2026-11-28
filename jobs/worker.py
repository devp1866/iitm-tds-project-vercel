"""Redis-backed analysis worker for Phase 1.

The worker shares the container's temporary filesystem with the web process.
Redis keeps the queue and short-lived status; uploaded files are deleted after
each job and are intentionally not persisted.
"""

import json
import os
import signal
import base64
import tempfile
import threading
import time

from jobs.job_queue import (
    QUEUE_KEY,
    PROCESSING_QUEUE_KEY,
    WORKER_HEARTBEAT_KEY,
    _get_redis,
    _run_analysis_job,
)
from models.db import update_job_status
from services.metrics import record_job_event

_running = True
JOB_TIMEOUT_SECONDS = int(os.getenv("JOB_TIMEOUT_SECONDS", "300"))  # 5-minute wall-clock max


def _stop(_signum, _frame):
    global _running
    _running = False


def _run_with_timeout(job_id: str, *args):
    """Run the analysis job in a thread; mark it timed-out if it exceeds the wall-clock limit."""
    result = {"timed_out": False}

    def target():
        try:
            _run_analysis_job(job_id, *args)
        except Exception:
            pass  # _run_analysis_job already calls update_job_status on failure

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout=JOB_TIMEOUT_SECONDS)
    if t.is_alive():
        result["timed_out"] = True
        record_job_event("timed_out")
        update_job_status(
            job_id, "error",
            error_msg=f"Analysis timed out after {JOB_TIMEOUT_SECONDS}s. Try a smaller file."
        )
    return result


def main():
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    queue = _get_redis()
    if queue is None:
        raise RuntimeError("UPSTASH_REDIS_TCP_URL is required for worker mode")

    # Recover jobs that were in-flight when the worker process stopped. The
    # queue is single-consumer in this deployment, so re-queueing these items
    # is safe and prevents a permanent pending state.
    stuck = queue.lrange(PROCESSING_QUEUE_KEY, 0, -1)
    if stuck:
        for item in stuck:
            queue.rpush(QUEUE_KEY, item)
        queue.delete(PROCESSING_QUEUE_KEY)

    def _heartbeat():
        while _running:
            try:
                queue.setex(WORKER_HEARTBEAT_KEY, 15, "1")
            except Exception:
                pass
            time.sleep(5)

    try:
        queue.setex(WORKER_HEARTBEAT_KEY, 15, "1")
    except Exception:
        pass
    threading.Thread(target=_heartbeat, daemon=True).start()

    try:
        while _running:
            item = queue.brpoplpush(QUEUE_KEY, PROCESSING_QUEUE_KEY, timeout=5)
            if not item:
                continue
            payload = {}
            upload_key = None
            try:
                payload = json.loads(item)
                upload_key = payload.get("upload_key")
                encoded = queue.get(upload_key) if upload_key else None
                if not encoded:
                    raise RuntimeError("Queued upload expired before worker picked it up")
                file_path = os.path.join(tempfile.gettempdir(), f"{payload['job_id']}.{payload['file_ext']}")
                with open(file_path, "wb") as handle:
                    handle.write(base64.b64decode(encoded))
                _run_with_timeout(
                    payload["job_id"],
                    file_path,
                    payload["filename"],
                    payload["file_ext"],
                    payload.get("enable_cleaning", False),
                    payload.get("owner_id", "local-dev"),
                    payload.get("sheet_name"),
                )
                if upload_key:
                    queue.delete(upload_key)
            except Exception as exc:
                job_id = payload.get("job_id") if payload else None
                if job_id:
                    update_job_status(job_id, "error", error_msg="Worker could not process this job.")
                print(f"worker job failure: {exc}", flush=True)
            finally:
                queue.lrem(PROCESSING_QUEUE_KEY, 1, item)
    finally:
        try:
            queue.delete(WORKER_HEARTBEAT_KEY)
        except Exception:
            pass


if __name__ == "__main__":
    main()
