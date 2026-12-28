"""
services/metrics.py — Autolysis v2
In-process operational telemetry (request counts, latency, jobs, LLM tokens/hits).
Stores only aggregate counters — never datasets, filenames, or prompt contents.
"""

import time
import threading

_LOCK = threading.Lock()
_STARTED_AT = time.time()

_METRICS = {
    "http": {
        "requests_total": 0,
        "errors_5xx": 0,
        "latency_ms_sum": 0.0,
    },
    "jobs": {
        "submitted": 0,
        "completed": 0,
        "failed": 0,
        "cancelled": 0,
        "timed_out": 0,
        "duration_ms_sum": 0.0,
    },
    "llm": {
        "calls": 0,
        "cache_hits": 0,
        "fallbacks": 0,
        "errors": 0,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "numeric_retries": 0,
        "numeric_unverified": 0,
    },
}


def record_request(status_code: int, duration_ms: float) -> None:
    """Record an HTTP request completion without storing any PII."""
    with _LOCK:
        _METRICS["http"]["requests_total"] += 1
        _METRICS["http"]["latency_ms_sum"] += max(0.0, float(duration_ms))
        if status_code >= 500:
            _METRICS["http"]["errors_5xx"] += 1


def record_job_event(event: str, duration_ms: float | None = None) -> None:
    """Increment job lifecycle counter (`submitted`, `completed`, `failed`, `cancelled`, `timed_out`)."""
    with _LOCK:
        if event in _METRICS["jobs"]:
            _METRICS["jobs"][event] += 1
        if duration_ms is not None:
            _METRICS["jobs"]["duration_ms_sum"] += max(0.0, float(duration_ms))


def record_llm_event(
    event: str,
    prompt_tokens: int = 0,
    output_tokens: int = 0,
) -> None:
    """Increment LLM operational counter and optional token totals."""
    with _LOCK:
        if event in _METRICS["llm"]:
            _METRICS["llm"][event] += 1
        if prompt_tokens > 0:
            _METRICS["llm"]["prompt_tokens"] += int(prompt_tokens)
        if output_tokens > 0:
            _METRICS["llm"]["output_tokens"] += int(output_tokens)


def get_metrics_snapshot() -> dict:
    """Return a JSON-serializable operational telemetry snapshot."""
    with _LOCK:
        http = dict(_METRICS["http"])
        jobs = dict(_METRICS["jobs"])
        llm = dict(_METRICS["llm"])

    req_total = http["requests_total"]
    finished_jobs = jobs["completed"] + jobs["failed"]
    return {
        "uptime_seconds": round(time.time() - _STARTED_AT, 1),
        "http": {
            "requests_total": req_total,
            "errors_5xx": http["errors_5xx"],
            "avg_latency_ms": round(http["latency_ms_sum"] / req_total, 2) if req_total else 0.0,
        },
        "jobs": {
            "submitted": jobs["submitted"],
            "completed": jobs["completed"],
            "failed": jobs["failed"],
            "cancelled": jobs["cancelled"],
            "timed_out": jobs["timed_out"],
            "avg_duration_ms": round(jobs["duration_ms_sum"] / finished_jobs, 2) if finished_jobs else 0.0,
        },
        "llm": llm,
    }
