"""
evals/run_eval.py — Autolysis v2 (Phase 4)
Offline-capable 18-dataset accuracy, messy-preflight, and hallucination harness.

Usage:
  python evals/run_eval.py --dry-run    # 100% offline, 0 API calls (CI safe)
  python evals/run_eval.py --live       # Runs live Gemini calls (costs tokens; opt-in only)

Synthetic fixtures only — zero PII or real user data.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import openpyxl
import polars as pl

from services.analysis import (
    build_analysis_context,
    detect_anomalies_ml,
    detect_outliers_iqr,
    get_column_info,
    perform_clustering,
    read_dataset,
)
from services.cleaning import auto_clean
from services.llm import PROMPT_VERSION, build_safe_llm_payload, get_llm_config
from services.messy_preflight import (
    DEFAULT_PREFLIGHT_FIXES,
    detect_frame_messiness,
    detect_xlsx_messiness,
)
from services.numeric_verifier import verify_story_claims

MANIFEST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets_manifest.json")


def _write_csv(path: str, text: str) -> str:
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return path


def _build_fixture(dataset_id: str, tmpdir: str, rng: random.Random) -> str:
    if dataset_id == "01_clean_saas":
        rows = ["order_date,region,seats,mrr_usd"]
        for i in range(40):
            rows.append(f"2026-01-{(i % 28) + 1:02d},{rng.choice(['NA','EU','APAC'])},{rng.randint(2,80)},{rng.randint(100,4500)}")
        return _write_csv(os.path.join(tmpdir, f"{dataset_id}.csv"), "\n".join(rows))

    if dataset_id == "02_currency_usd_inr":
        return _write_csv(
            os.path.join(tmpdir, f"{dataset_id}.csv"),
            'item,price_usd,cost_inr\nA,"$1,234.50","₹50,000"\nB,"$980.00","₹42,100"\nC,"$2,450.25","₹1,05,000"\nD,"$310.75","₹15,000"\n',
        )

    if dataset_id == "03_currency_eur_aed":
        return _write_csv(
            os.path.join(tmpdir, f"{dataset_id}.csv"),
            'region,rev_eur,fee_aed\nEU,"€120,50","AED 450"\nEU,"€980,00","AED 1200"\nME,"€240,25","AED 890"\nME,"€1.250,75","AED 300"\n',
        )

    if dataset_id == "04_european_decimals":
        return _write_csv(
            os.path.join(tmpdir, f"{dataset_id}.csv"),
            "sku;amount;discount\nA;1.234,56;12,5\nB;2.345,67;8,25\nC;987,65;5,0\nD;4.567,89;15,75\n",
        )

    if dataset_id == "05_indian_grouping":
        return _write_csv(
            os.path.join(tmpdir, f"{dataset_id}.csv"),
            'city,annual_rev\nMumbai,"₹12,50,000"\nDelhi,"₹8,75,500"\nBengaluru,"₹22,10,000"\nPune,"₹4,20,250"\n',
        )

    if dataset_id == "06_merged_header_xlsx":
        p = os.path.join(tmpdir, f"{dataset_id}.xlsx")
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["Revenue", None, "Cost", None])
        ws.merge_cells("A1:B1")
        ws.merge_cells("C1:D1")
        ws.append(["Q1", "Q2", "Q1", "Q2"])
        ws.append([100, 120, 60, 70])
        ws.append([200, 210, 90, 95])
        ws.append([150, 180, 80, 85])
        wb.save(p)
        wb.close()
        return p

    if dataset_id == "07_title_rows_xlsx":
        p = os.path.join(tmpdir, f"{dataset_id}.xlsx")
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["Quarterly Finance Report"])
        ws.append(["Confidential — Internal Use"])
        ws.append([None])
        ws.append(["dept", "headcount", "budget"])
        ws.append(["Engineering", 24, 520000])
        ws.append(["Sales", 18, 310000])
        ws.append(["Support", 12, 140000])
        wb.save(p)
        wb.close()
        return p

    if dataset_id == "08_blank_and_footer_xlsx":
        p = os.path.join(tmpdir, f"{dataset_id}.xlsx")
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["region", "sales", "units"])
        ws.append(["North", 100, 5])
        ws.append([None, None, None])
        ws.append(["South", 200, 9])
        ws.append(["Grand Total", 300, 14])
        wb.save(p)
        wb.close()
        return p

    if dataset_id == "09_mixed_dates_dmy_iso":
        return _write_csv(
            os.path.join(tmpdir, f"{dataset_id}.csv"),
            "order_date,amount\n2026-01-15,100\n21/01/2026,200\n25/02/2026,300\n2026-03-01,400\n",
        )

    if dataset_id == "10_ambiguous_dates":
        return _write_csv(
            os.path.join(tmpdir, f"{dataset_id}.csv"),
            "event_date,score\n01/02/2026,10\n03/04/2026,20\n05/06/2026,30\n07/08/2026,40\n",
        )

    if dataset_id == "11_high_null_column":
        rows = ["id,mostly_empty,value"]
        for i in range(25):
            rows.append(f"{i},,{i * 3.5:.1f}")
        rows.append("25,present,91.0")
        return _write_csv(os.path.join(tmpdir, f"{dataset_id}.csv"), "\n".join(rows))

    if dataset_id == "12_skewed_outliers":
        rows = ["id,revenue"]
        for i in range(30):
            val = 500000 if i == 29 else rng.randint(100, 300)
            rows.append(f"{i},{val}")
        return _write_csv(os.path.join(tmpdir, f"{dataset_id}.csv"), "\n".join(rows))

    if dataset_id == "13_time_series_daily":
        rows = ["dt,visits"]
        for d in range(1, 32):
            rows.append(f"2026-03-{d:02d},{1000 + d * 15 + rng.randint(-40, 40)}")
        return _write_csv(os.path.join(tmpdir, f"{dataset_id}.csv"), "\n".join(rows))

    if dataset_id == "14_arabic_headers":
        return _write_csv(
            os.path.join(tmpdir, f"{dataset_id}.csv"),
            "المنطقة,المبيعات,الطلبات\nالرياض,1500,12\nدبي,2800,24\nالقاهرة,950,8\nعمان,1100,10\n",
        )

    if dataset_id == "15_hindi_headers":
        return _write_csv(
            os.path.join(tmpdir, f"{dataset_id}.csv"),
            "शहर,बिक्री,ग्राहक\nमुंबई,4500,32\nदिल्ली,3800,28\nजयपुर,1900,15\nइंदौर,2200,19\n",
        )

    if dataset_id == "16_categorical_only":
        rows = ["country,segment,status"]
        for _ in range(20):
            rows.append(f"{rng.choice(['US','IN','DE','AE'])},{rng.choice(['SMB','ENT'])},{rng.choice(['active','churn'])}")
        return _write_csv(os.path.join(tmpdir, f"{dataset_id}.csv"), "\n".join(rows))

    if dataset_id == "17_tiny_under_10_rows":
        return _write_csv(
            os.path.join(tmpdir, f"{dataset_id}.csv"),
            "metric,val\nalpha,10\nbeta,20\ngamma,30\ndelta,40\n",
        )

    # 18_wide_25_cols
    header = ",".join(f"c{i}" for i in range(25))
    lines = [header]
    for _ in range(20):
        lines.append(",".join(str(rng.randint(1, 100)) for _ in range(25)))
    return _write_csv(os.path.join(tmpdir, f"{dataset_id}.csv"), "\n".join(lines))


def run_eval(dry_run: bool = True) -> dict:
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)

    rng = random.Random(manifest.get("seed", 42))
    started = time.perf_counter()
    results = []
    eda_passed = 0
    preflight_passed = 0
    synthetic_caught = 0
    synthetic_total = 0
    live_hallucinations = 0
    live_checked = 0
    live_fallbacks = 0

    with tempfile.TemporaryDirectory(prefix="autolysis_eval_") as tmpdir:
        for spec in manifest["datasets"]:
            ds_id = spec["id"]
            fmt = spec["format"]
            expected = set(spec.get("expected_issues", []))
            entry = {"id": ds_id, "format": fmt, "eda_ok": False, "preflight_ok": False}

            try:
                path = _build_fixture(ds_id, tmpdir, rng)
                if fmt == "xlsx":
                    mess = detect_xlsx_messiness(path)
                else:
                    sep = ";" if ds_id == "04_european_decimals" else ","
                    raw_df = pl.read_csv(path, separator=sep, infer_schema_length=0, ignore_errors=True)
                    mess = detect_frame_messiness(raw_df)
                found_kinds = {item["kind"] for item in mess.get("issues", [])}
                entry["detected_issues"] = sorted(found_kinds)
                entry["preflight_ok"] = expected.issubset(found_kinds)
                if entry["preflight_ok"]:
                    preflight_passed += 1

                df = read_dataset(path, fmt, preflight_fixes=DEFAULT_PREFLIGHT_FIXES)
                df, _ = auto_clean(df)
                col_info = get_column_info(df)
                outliers = detect_outliers_iqr(df)
                anomalies = detect_anomalies_ml(df)
                clustering = perform_clustering(df)
                ctx = build_analysis_context(df, col_info, outliers, anomalies, clustering, os.path.basename(path))
                safe = build_safe_llm_payload(ctx)

                # Exercise numeric verifier offline with synthetic hallucination vs ground truth
                num_agg = safe.get("numeric_aggregates", {})
                if num_agg:
                    first_col, stats = next(iter(num_agg.items()))
                    true_mean = float(stats["mean"])
                    synthetic_total += 1
                    bad_story = f"## Key Statistics\n- Claim [{first_col}: mean={true_mean * 1.45 + 999:.2f}]"
                    bad_check = verify_story_claims(bad_story, safe)
                    good_story = f"## Key Statistics\n- Claim [{first_col}: mean={true_mean:.2f}]"
                    good_check = verify_story_claims(good_story, safe)
                    if (not bad_check["verified"]) and good_check["verified"]:
                        synthetic_caught += 1

                ds_started = time.perf_counter()
                if not dry_run:
                    from services.llm import generate_story
                    story = generate_story(ctx, bypass_cache=True)
                    is_fallback = "Automated statistical profiling analyzed **" in story and "## Key Statistics & Patterns" in story
                    if is_fallback:
                        live_fallbacks += 1
                    entry["live_is_fallback"] = is_fallback
                    v = verify_story_claims(story, safe)
                    live_checked += v["checked_count"]
                    live_hallucinations += len(v["mismatches"])
                    entry["live_verified"] = v["verified"]
                    entry["live_latency_ms"] = round((time.perf_counter() - ds_started) * 1000, 1)

                entry["rows_after"] = df.height
                entry["cols_after"] = df.width
                entry["eda_ok"] = True
                eda_passed += 1
            except Exception as exc:
                entry["error"] = str(exc)[:200]
            results.append(entry)

    total = len(manifest["datasets"])
    llm_cfg = get_llm_config()
    hallucination_rate = (live_hallucinations / live_checked) if live_checked else 0.0
    latencies = sorted(r["live_latency_ms"] for r in results if "live_latency_ms" in r)
    if latencies:
        mid = len(latencies) // 2
        median_latency_ms = latencies[mid] if len(latencies) % 2 == 1 else round((latencies[mid - 1] + latencies[mid]) / 2, 1)
    else:
        median_latency_ms = None
    summary = {
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "mode": "dry_run" if dry_run else "live",
        "prompt_version": PROMPT_VERSION,
        "seed": manifest.get("seed", 42),
        "model_id": llm_cfg["primary_model"],
        "backend": llm_cfg["backend"],
        "datasets_total": total,
        "eda_pass_rate": round(eda_passed / total, 4),
        "preflight_detect_rate": round(preflight_passed / total, 4),
        "synthetic_hallucination_catch_rate": round(synthetic_caught / synthetic_total, 4) if synthetic_total else 1.0,
        "live_claims_checked": live_checked,
        "live_fallbacks": live_fallbacks,
        "live_hallucination_rate": round(hallucination_rate, 4),
        "latency_median_ms": median_latency_ms,
        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        "results": results,
    }
    return summary


def main() -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Autolysis v2 18-dataset eval harness")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Offline run (0 API calls, default)")
    group.add_argument("--live", action="store_true", help="Run live Gemini calls (incurs token usage)")
    parser.add_argument("--save-public", action="store_true", help="Write sanitized summary to evals/results/latest_public_summary.json")
    args = parser.parse_args()

    dry_run = not args.live
    report = run_eval(dry_run=dry_run)
    public_summary = {k: v for k, v in report.items() if k != "results"}
    print(json.dumps(public_summary, indent=2))
    if not dry_run and (report["live_claims_checked"] == 0 or report["live_fallbacks"] >= report["datasets_total"]):
        print("ERROR: Live eval fell back or checked 0 live claims. Refusing to publish summary.")
        return 1
    if not dry_run and report["live_hallucination_rate"] >= 0.02:
        print(f"WARNING: Live hallucination rate {report['live_hallucination_rate']} >= 2% target.")
        if args.save_public:
            out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "latest_public_summary.json"), "w", encoding="utf-8") as fh:
                json.dump(public_summary, fh, indent=2)
                fh.write("\n")
        return 1
    if args.save_public:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "latest_public_summary.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(public_summary, fh, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
