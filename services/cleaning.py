"""
services/cleaning.py — Autolysis v2
Configurable rule-based automated data cleaning pipeline (Polars-powered).

Supports 6 toggleable rules controlled via an allowlisted recipe dict:
  - drop_high_null_cols   (bool, default True; null_threshold float in [0.1, 1.0], default 0.85)
  - trim_whitespace       (bool, default True)
  - cast_numeric_strings  (bool, default True)
  - parse_dates           (bool, default True)
  - impute_numeric_median (bool, default True)
  - dedupe_rows           (bool, default True)

Passing recipe=None preserves full backward compatibility with auto_clean(df).
"""

import json
import re
from typing import Any, Tuple

import polars as pl
import structlog

logger = structlog.get_logger()

MISSING_DROP_THRESHOLD = 0.85

DEFAULT_CLEANING_RECIPE: dict[str, Any] = {
    "drop_high_null_cols": True,
    "null_threshold": MISSING_DROP_THRESHOLD,
    "trim_whitespace": True,
    "cast_numeric_strings": True,
    "parse_dates": True,
    "impute_numeric_median": True,
    "dedupe_rows": True,
}

_BOOL_RULE_KEYS = (
    "drop_high_null_cols",
    "trim_whitespace",
    "cast_numeric_strings",
    "parse_dates",
    "impute_numeric_median",
    "dedupe_rows",
)

_NUMERIC_TYPES = (
    pl.Int8, pl.Int16, pl.Int32, pl.Int64,
    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
    pl.Float32, pl.Float64,
)

_STRING_TYPES = (pl.Utf8, pl.String)

# Simple non-backtracking patterns for strict string-to-number / ISO date casting
_NUMERIC_STR_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?$")


def parse_cleaning_recipe(raw: Any) -> dict[str, Any]:
    """Validate and normalize a cleaning recipe dict or JSON string.

    Unknown keys are ignored. Invalid JSON, non-object payloads, non-boolean
    toggles, or out-of-range ``null_threshold`` raise ``ValueError``.
    """
    if raw is None or raw == "":
        return dict(DEFAULT_CLEANING_RECIPE)

    if isinstance(raw, str):
        if len(raw) > 8_192:
            raise ValueError("cleaning_recipe JSON is too large.")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid cleaning_recipe JSON: {exc.msg}") from exc
    elif isinstance(raw, dict):
        data = raw
    else:
        raise ValueError("cleaning_recipe must be a JSON object.")

    if not isinstance(data, dict):
        raise ValueError("cleaning_recipe must be a JSON object.")

    recipe = dict(DEFAULT_CLEANING_RECIPE)
    for key in _BOOL_RULE_KEYS:
        if key in data:
            val = data[key]
            if not isinstance(val, bool):
                raise ValueError(f"cleaning_recipe.{key} must be a boolean.")
            recipe[key] = val

    if "null_threshold" in data:
        val = data["null_threshold"]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError("cleaning_recipe.null_threshold must be a number between 0.1 and 1.0.")
        fval = float(val)
        if not (0.1 <= fval <= 1.0):
            raise ValueError("cleaning_recipe.null_threshold must be between 0.1 and 1.0.")
        recipe["null_threshold"] = round(fval, 4)

    return recipe


def _total_nulls(df: pl.DataFrame) -> int:
    if df.width == 0 or df.height == 0:
        return 0
    return int(sum(df[col].null_count() for col in df.columns))


def _record_rule(
    rule_results: list[dict[str, Any]],
    rule: str,
    enabled: bool,
    rows_before: int,
    rows_after: int,
    nulls_before: int,
    nulls_after: int,
    affected_columns: list[str],
    summary: str,
) -> None:
    rule_results.append({
        "rule": rule,
        "enabled": enabled,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "nulls_before": nulls_before,
        "nulls_after": nulls_after,
        "affected_columns": affected_columns,
        "summary": summary,
    })


def auto_clean(
    df: pl.DataFrame,
    recipe: dict[str, Any] | str | None = None,
) -> Tuple[pl.DataFrame, dict[str, Any]]:
    """Run the configurable rule-based cleaning pipeline on a Polars DataFrame.

    Returns ``(cleaned_df, report)`` with backward-compatible summary keys plus
    ``recipe`` and per-rule ``rule_results`` before/after metrics.
    """
    cfg = parse_cleaning_recipe(recipe)
    rows_before = df.height
    cols_before = df.width
    actions: list[str] = []
    dropped_columns: list[str] = []
    imputed_columns: list[str] = []
    rule_results: list[dict[str, Any]] = []
    dupes = 0

    if rows_before == 0 or cols_before == 0:
        return df, {
            "actions": [],
            "dropped_columns": [],
            "imputed_columns": [],
            "duplicates_removed": 0,
            "rows_before": rows_before,
            "rows_after": rows_before,
            "cols_before": cols_before,
            "cols_after": cols_before,
            "recipe": cfg,
            "rule_results": rule_results,
        }

    # ── Rule 1: Drop columns above missing-value threshold ────────────────
    r_b, n_b = df.height, _total_nulls(df)
    threshold = float(cfg["null_threshold"])
    if cfg["drop_high_null_cols"]:
        null_fracs = {col: df[col].null_count() / df.height for col in df.columns}
        cols_to_drop = [c for c, frac in null_fracs.items() if frac > threshold]
        if cols_to_drop:
            df = df.drop(cols_to_drop)
            dropped_columns = cols_to_drop
            msg = (
                f"Dropped {len(cols_to_drop)} column(s) with >{int(round(threshold * 100))}% "
                f"missing values: {', '.join(cols_to_drop)}"
            )
            actions.append(msg)
            logger.info("cleaning_drop_cols", dropped=cols_to_drop, threshold=threshold)
        else:
            msg = f"No columns exceeded {int(round(threshold * 100))}% missing values."
        _record_rule(rule_results, "drop_high_null_cols", True, r_b, df.height, n_b, _total_nulls(df), cols_to_drop, msg)
    else:
        _record_rule(rule_results, "drop_high_null_cols", False, r_b, r_b, n_b, n_b, [], "Skipped (disabled).")

    # ── Rule 2: Trim whitespace in string columns ─────────────────────────
    r_b, n_b = df.height, _total_nulls(df)
    trimmed_cols: list[str] = []
    if cfg["trim_whitespace"]:
        exprs = []
        for col in df.columns:
            if df[col].dtype not in _STRING_TYPES:
                continue
            stripped = pl.col(col).str.strip_chars()
            changed = df.select((pl.col(col) != stripped).fill_null(False).sum()).item()
            if changed:
                # Normalize empty trimmed strings to null so later rules see them accurately
                exprs.append(
                    pl.when(stripped == "").then(None).otherwise(stripped).alias(col)
                )
                trimmed_cols.append(col)
        if exprs:
            df = df.with_columns(exprs)
            msg = f"Trimmed leading/trailing whitespace in {len(trimmed_cols)} column(s): {', '.join(trimmed_cols)}"
            actions.append(msg)
            logger.info("cleaning_trimmed", cols=trimmed_cols)
        else:
            msg = "No whitespace trimming needed."
        _record_rule(rule_results, "trim_whitespace", True, r_b, df.height, n_b, _total_nulls(df), trimmed_cols, msg)
    else:
        _record_rule(rule_results, "trim_whitespace", False, r_b, r_b, n_b, n_b, [], "Skipped (disabled).")

    # ── Rule 3: Cast numeric strings to Float64 ───────────────────────────
    r_b, n_b = df.height, _total_nulls(df)
    cast_cols: list[str] = []
    if cfg["cast_numeric_strings"]:
        for col in list(df.columns):
            if df[col].dtype not in _STRING_TYPES:
                continue
            non_null = df[col].drop_nulls()
            if non_null.len() == 0:
                continue
            sample = non_null.head(200).to_list()
            # Clean optional comma grouping only when every sample looks numeric
            matched = sum(1 for v in sample if _NUMERIC_STR_RE.match(str(v).replace(",", "")))
            if matched / len(sample) >= 0.9:
                cleaned_expr = pl.col(col).str.replace_all(",", "").cast(pl.Float64, strict=False).alias(col)
                df = df.with_columns(cleaned_expr)
                cast_cols.append(col)
        if cast_cols:
            msg = f"Cast {len(cast_cols)} numeric-text column(s) to float: {', '.join(cast_cols)}"
            actions.append(msg)
            logger.info("cleaning_cast_numeric", cols=cast_cols)
        else:
            msg = "No numeric-text columns required casting."
        _record_rule(rule_results, "cast_numeric_strings", True, r_b, df.height, n_b, _total_nulls(df), cast_cols, msg)
    else:
        _record_rule(rule_results, "cast_numeric_strings", False, r_b, r_b, n_b, n_b, [], "Skipped (disabled).")

    # ── Rule 4: Parse ISO date strings to Date/Datetime ───────────────────
    r_b, n_b = df.height, _total_nulls(df)
    parsed_date_cols: list[str] = []
    if cfg["parse_dates"]:
        for col in list(df.columns):
            if df[col].dtype not in _STRING_TYPES:
                continue
            non_null = df[col].drop_nulls()
            if non_null.len() == 0:
                continue
            sample = non_null.head(200).to_list()
            matched = sum(1 for v in sample if _ISO_DATE_RE.match(str(v)))
            if matched / len(sample) >= 0.9:
                has_time = any(("T" in str(v) or " " in str(v)) for v in sample)
                try:
                    if has_time:
                        parsed = pl.col(col).str.to_datetime(strict=False).alias(col)
                    else:
                        parsed = pl.col(col).str.to_date("%Y-%m-%d", strict=False).alias(col)
                    df = df.with_columns(parsed)
                    parsed_date_cols.append(col)
                except Exception as exc:
                    logger.warning("cleaning_date_parse_skipped", col=col, error=str(exc)[:100])
        if parsed_date_cols:
            msg = f"Parsed {len(parsed_date_cols)} ISO date column(s): {', '.join(parsed_date_cols)}"
            actions.append(msg)
            logger.info("cleaning_dates_parsed", cols=parsed_date_cols)
        else:
            msg = "No ISO date-text columns required parsing."
        _record_rule(rule_results, "parse_dates", True, r_b, df.height, n_b, _total_nulls(df), parsed_date_cols, msg)
    else:
        _record_rule(rule_results, "parse_dates", False, r_b, r_b, n_b, n_b, [], "Skipped (disabled).")

    # ── Rule 5: Impute numeric nulls with median ──────────────────────────
    r_b, n_b = df.height, _total_nulls(df)
    if cfg["impute_numeric_median"]:
        for col in df.columns:
            if df[col].dtype not in _NUMERIC_TYPES:
                continue
            null_count = df[col].null_count()
            if null_count == 0:
                continue
            median_val = df[col].drop_nulls().median()
            if median_val is not None:
                df = df.with_columns(pl.col(col).fill_null(median_val))
                imputed_columns.append(col)
                actions.append(
                    f"Imputed {null_count} missing value(s) in '{col}' "
                    f"with median ({median_val:.4g})"
                )
                logger.info("cleaning_imputed", col=col, null_count=null_count)
        msg = (
            f"Imputed missing values with median in {len(imputed_columns)} numeric column(s)."
            if imputed_columns
            else "No numeric missing values required imputation."
        )
        _record_rule(rule_results, "impute_numeric_median", True, r_b, df.height, n_b, _total_nulls(df), imputed_columns, msg)
    else:
        _record_rule(rule_results, "impute_numeric_median", False, r_b, r_b, n_b, n_b, [], "Skipped (disabled).")

    # ── Rule 6: Remove fully duplicate rows ───────────────────────────────
    r_b, n_b = df.height, _total_nulls(df)
    if cfg["dedupe_rows"] and df.width > 0:
        dupes = df.height - df.unique().height
        if dupes > 0:
            df = df.unique(maintain_order=True)
            msg = f"Removed {dupes} fully duplicate row(s)"
            actions.append(msg)
            logger.info("cleaning_duplicates_removed", count=dupes)
        else:
            msg = "No duplicate rows found."
        _record_rule(rule_results, "dedupe_rows", True, r_b, df.height, n_b, _total_nulls(df), [], msg)
    else:
        _record_rule(rule_results, "dedupe_rows", False, r_b, r_b, n_b, n_b, [], "Skipped (disabled).")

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
        "recipe": cfg,
        "rule_results": rule_results,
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
