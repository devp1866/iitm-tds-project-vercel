"""
services/cleaning.py — Autolysis v2
Optional automated data cleaning pipeline (Polars-powered).
Activated only when the user explicitly enables the toggle.

Cleaning steps (in order):
1. Drop columns where >85% of values are missing
2. Impute numeric nulls with column median
3. Remove fully duplicate rows
4. Return a human-readable report for the LLM narrative

Returns (cleaned_df: pl.DataFrame, report: dict)
"""

import polars as pl
import structlog
from typing import Tuple

logger = structlog.get_logger()

MISSING_DROP_THRESHOLD = 0.85


def auto_clean(df: pl.DataFrame) -> Tuple[pl.DataFrame, dict]:
    """
    Run the automated cleaning pipeline on a Polars DataFrame.

    Returns:
        (cleaned_df, report) where report contains:
            - "actions": list[str] — human-readable steps applied
            - "dropped_columns": list[str]
            - "imputed_columns": list[str]
            - "duplicates_removed": int
            - "rows_before"/"rows_after"
            - "cols_before"/"cols_after"
    """
    rows_before = df.height
    cols_before = df.width
    actions: list[str] = []
    dropped_columns: list[str] = []
    imputed_columns: list[str] = []

    if rows_before == 0:
        return df, {
            "actions": [],
            "dropped_columns": [],
            "imputed_columns": [],
            "duplicates_removed": 0,
            "rows_before": 0,
            "rows_after": 0,
            "cols_before": cols_before,
            "cols_after": cols_before,
        }

    # ── Step 1: Drop columns with too many missing values ─────────────────
    null_fracs = {
        col: df[col].null_count() / rows_before
        for col in df.columns
    }
    cols_to_drop = [c for c, frac in null_fracs.items() if frac > MISSING_DROP_THRESHOLD]
    if cols_to_drop:
        df = df.drop(cols_to_drop)
        dropped_columns = cols_to_drop
        actions.append(
            f"Dropped {len(cols_to_drop)} column(s) with >{int(MISSING_DROP_THRESHOLD*100)}% "
            f"missing values: {', '.join(cols_to_drop)}"
        )
        logger.info("cleaning_drop_cols", dropped=cols_to_drop)

    # ── Step 2: Impute numeric nulls with median ───────────────────────────
    numeric_types = (
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
        pl.Float32, pl.Float64,
    )
    for col in df.columns:
        if df[col].dtype not in numeric_types:
            continue
        null_count = df[col].null_count()
        if null_count == 0:
            continue
        median_val = df[col].drop_nulls().median()
        if median_val is not None:
            df = df.with_columns(
                pl.col(col).fill_null(median_val)
            )
            imputed_columns.append(col)
            actions.append(
                f"Imputed {null_count} missing value(s) in '{col}' "
                f"with median ({median_val:.4g})"
            )
            logger.info("cleaning_imputed", col=col, null_count=null_count)

    # ── Step 3: Remove fully duplicate rows ───────────────────────────────
    dupes = df.height - df.unique().height
    if dupes > 0:
        df = df.unique()
        actions.append(f"Removed {dupes} fully duplicate row(s)")
        logger.info("cleaning_duplicates_removed", count=dupes)

    rows_after = df.height
    cols_after = df.width

    report = {
        "actions": actions,
        "dropped_columns": dropped_columns,
        "imputed_columns": imputed_columns,
        "duplicates_removed": dupes,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "cols_before": cols_before,
        "cols_after": cols_after,
    }

    if actions:
        logger.info(
            "cleaning_complete",
            actions_taken=len(actions),
            rows_removed=rows_before - rows_after,
            cols_removed=cols_before - cols_after,
        )
    else:
        logger.info("cleaning_no_changes_needed")

    return df, report
