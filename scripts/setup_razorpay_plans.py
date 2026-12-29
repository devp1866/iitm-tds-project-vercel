r"""
scripts/setup_razorpay_plans.py — Idempotent Razorpay Plan Bootstrap Helper

Creates (or reuses existing) Razorpay subscription plans matching services/billing/base.py
and prints ONLY the `RAZORPAY_PLAN_*=plan_...` lines to add to `.env` or Render.
Never prints RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET, or any secret values.

Usage:
    .\venv\Scripts\python.exe scripts/setup_razorpay_plans.py
    .\venv\Scripts\python.exe scripts/setup_razorpay_plans.py --currency INR
"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.billing.base import BILLING_SKUS, get_razorpay_plan_env_name
from services.billing.razorpay_provider import RazorpayProvider


def main() -> int:
    parser = argparse.ArgumentParser(description="Create/reuse Autolysis Razorpay subscription plans.")
    parser.add_argument(
        "--currency",
        choices=("INR", "USD", "ALL"),
        default="ALL",
        help="Currency plans to ensure (default: ALL).",
    )
    args = parser.parse_args()
    load_dotenv(os.path.join(os.getcwd(), ".env"))

    currencies = ["INR", "USD"] if args.currency == "ALL" else [args.currency]
    provider = RazorpayProvider()
    print("# Paste these lines into your .env / Render environment variables:")
    for sku, item in BILLING_SKUS.items():
        if item["kind"] != "subscription":
            continue
        for cur in currencies:
            env_name = get_razorpay_plan_env_name(sku, cur)
            try:
                plan_id = provider.ensure_plan(sku, cur)
                print(f"{env_name}={plan_id}")
            except Exception as exc:
                print(f"# ERROR for {env_name}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
