"""
tests/bench_rss.py — Measure peak OS RSS of the Autolysis analysis pipeline
on synthetic 1 MB, 10 MB, and 45 MB CSV files against the 420 MB Render budget.

Usage:
    python tests/bench_rss.py
"""

import gc
import os
import sys
import tempfile
import time

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from services.analysis import (  # noqa: E402
    build_analysis_context,
    detect_anomalies_ml,
    detect_outliers_iqr,
    get_column_info,
    perform_clustering,
    read_dataset,
)
from services.visualizations import generate_smart_charts  # noqa: E402

TARGET_PEAK_MB = 420.0


def _current_rss_mb() -> float:
    """Return current process RSS in MiB using stdlib only."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / (1024 * 1024)
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
    return usage / divisor


def _write_synthetic_csv(path: str, target_mb: float) -> tuple[int, float]:
    rng = np.random.default_rng(42)
    header = "order_id,region,plan_tier,seats,mrr_usd,churn_risk,support_tickets,notes\n"
    # ~110 bytes per row with realistic padding text so 45 MB stays ~400k rows
    # (Polars caps at MAX_ROWS=100_000, matching production behavior).
    target_bytes = int(target_mb * 1024 * 1024)
    regions = ("North America", "Europe", "Asia Pacific", "Latin America", "Middle East")
    tiers = ("Starter", "Pro", "Enterprise")
    written = 0
    row_id = 0
    chunk_size = 5_000

    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(header)
        written += len(header)
        while written < target_bytes:
            lines = []
            for _ in range(chunk_size):
                r_idx = row_id % len(regions)
                t_idx = row_id % len(tiers)
                seats = int(rng.integers(1, 150))
                mrr = round(seats * float(rng.uniform(25, 80)), 2)
                churn = round(float(rng.uniform(0.02, 0.85)), 4)
                tickets = int(rng.integers(0, 12))
                note = "Synthetic benchmark payload record for RSS validation."
                lines.append(
                    f"ORD-{row_id:07d},{regions[r_idx]},{tiers[t_idx]},{seats},{mrr},{churn},{tickets},{note}\n"
                )
                row_id += 1
            block = "".join(lines)
            handle.write(block)
            written += len(block)

    actual_mb = os.path.getsize(path) / (1024 * 1024)
    return row_id, actual_mb


def run_benchmark(sizes_mb: tuple[float, ...] = (1.0, 10.0, 45.0)) -> int:
    print(f"Autolysis RSS Benchmark (target peak < {TARGET_PEAK_MB:.0f} MB)")
    print("-" * 72)
    baseline = _current_rss_mb()
    print(f"Baseline peak RSS: {baseline:.1f} MB")

    max_seen = baseline
    with tempfile.TemporaryDirectory() as tmpdir:
        for size_mb in sizes_mb:
            csv_path = os.path.join(tmpdir, f"bench_{int(size_mb)}mb.csv")
            rows_written, actual_mb = _write_synthetic_csv(csv_path, size_mb)

            t0 = time.perf_counter()
            df = read_dataset(csv_path, "csv")
            col_info = get_column_info(df)
            outliers = detect_outliers_iqr(df)
            anomalies = detect_anomalies_ml(df)
            clustering = perform_clustering(df)
            context = build_analysis_context(df, col_info, outliers, anomalies, clustering, os.path.basename(csv_path))
            charts = generate_smart_charts(df, anomalies)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            rows_loaded = df.height
            n_charts = len(charts)

            del df, col_info, outliers, anomalies, clustering, context, charts
            gc.collect()

            peak_mb = _current_rss_mb()
            max_seen = max(max_seen, peak_mb)
            status = "PASS" if peak_mb < TARGET_PEAK_MB else "FAIL"
            print(
                f"[{status}] {actual_mb:5.1f} MB CSV ({rows_written:>7,} rows written, "
                f"{rows_loaded:>7,} loaded, {n_charts} charts) | "
                f"{elapsed_ms:7.0f} ms | Peak RSS: {peak_mb:6.1f} MB"
            )

    print("-" * 72)
    print(f"Overall Peak RSS: {max_seen:.1f} MB (limit: {TARGET_PEAK_MB:.0f} MB)")
    return 0 if max_seen < TARGET_PEAK_MB else 1


if __name__ == "__main__":
    raise SystemExit(run_benchmark())
