"""
services/recipe_export.py — Autolysis v2
Deterministic, zero-LLM-token reproducible analysis recipe generator.

Generates:
  - Python script (`.py`)
  - Jupyter notebook (`.ipynb`, nbformat v4)
  - DuckDB / ANSI SQL script (`.sql`)

Every dataset filename, column name, and string value is strictly escaped
(`repr()` / `json.dumps()` for Python, doubled double-quotes for SQL
identifiers, doubled single-quotes for SQL string literals) so adversarial
column names can never inject code or break syntax.
"""

import json
from typing import Any

SUPPORTED_RECIPE_FORMATS = {"py", "ipynb", "sql"}


def _py_lit(value: Any) -> str:
    """Return a single-line safe Python literal string."""
    if isinstance(value, str):
        cleaned = value.replace("\x00", "")
        return repr(cleaned)
    return json.dumps(value, ensure_ascii=False)


def _sql_ident(name: str) -> str:
    """Quote a SQL identifier safely for DuckDB/Postgres."""
    cleaned = str(name or "col").replace("\x00", "").replace("\r", " ").replace("\n", " ")
    return '"' + cleaned.replace('"', '""') + '"'


def _sql_str(value: str) -> str:
    """Quote a SQL string literal safely."""
    cleaned = str(value or "").replace("\x00", "")
    return "'" + cleaned.replace("'", "''") + "'"


def _safe_comment(text: str) -> str:
    return str(text or "").replace("\x00", "").replace("\r", " ").replace("\n", " ")


def _build_python_sections(context: dict[str, Any]) -> dict[str, str]:
    filename = str(context.get("filename") or "dataset.csv")
    numeric_cols = list((context.get("numeric_aggregates") or {}).keys())
    cat_cols = list((context.get("cat_aggregates") or {}).keys())
    cleaning = context.get("cleaning_report") or {}
    recipe = cleaning.get("recipe") if isinstance(cleaning.get("recipe"), dict) else {}
    anomaly = context.get("anomaly_summary") or {}
    clustering = context.get("clustering") or {}
    outliers = context.get("outliers") or {}

    contamination = anomaly.get("contamination_used", 0.05)
    try:
        contamination = min(0.5, max(0.001, float(contamination)))
    except (TypeError, ValueError):
        contamination = 0.05

    k_val = clustering.get("k")
    try:
        k_val = max(2, int(k_val)) if k_val is not None else 3
    except (TypeError, ValueError):
        k_val = 3

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "csv"
    reader_line = {
        "tsv": 'df = pl.read_csv(DATA_PATH, separator="\\t", try_parse_dates=True, ignore_errors=True)',
        "json": "df = pl.read_json(DATA_PATH)",
        "parquet": "df = pl.read_parquet(DATA_PATH)",
        "xlsx": 'df = pl.read_excel(DATA_PATH, engine="openpyxl")',
    }.get(ext, "df = pl.read_csv(DATA_PATH, try_parse_dates=True, ignore_errors=True)")

    load_block = "\n".join([
        '"""Reproducible Autolysis v2 analysis recipe (0 LLM tokens)."""',
        "import polars as pl",
        "import numpy as np",
        "from sklearn.cluster import KMeans",
        "from sklearn.ensemble import IsolationForest",
        "from sklearn.preprocessing import StandardScaler",
        "",
        f"DATA_PATH = {_py_lit(filename)}",
        f"NUMERIC_COLS = {_py_lit(numeric_cols)}",
        f"CAT_COLS = {_py_lit(cat_cols)}",
        f"CLEANING_RECIPE = {_py_lit(recipe)}",
        "",
        reader_line,
        'print("Loaded shape:", df.shape)',
    ])

    clean_lines = [
        "# Apply cleaning recipe rules (matches services/cleaning.py)",
        "if CLEANING_RECIPE:",
        '    rows_before = df.height',
        '    if CLEANING_RECIPE.get("drop_high_null_cols") and rows_before > 0:',
        '        thr = float(CLEANING_RECIPE.get("null_threshold", 0.85))',
        "        drop_cols = [c for c in df.columns if df[c].null_count() / rows_before > thr]",
        "        if drop_cols:",
        "            df = df.drop(drop_cols)",
        '    if CLEANING_RECIPE.get("trim_whitespace"):',
        "        str_cols = [c for c in df.columns if df[c].dtype in (pl.Utf8, pl.String)]",
        "        if str_cols:",
        '            df = df.with_columns([pl.when(pl.col(c).str.strip_chars() == "").then(None).otherwise(pl.col(c).str.strip_chars()).alias(c) for c in str_cols])',
        '    if CLEANING_RECIPE.get("impute_numeric_median"):',
        "        for col in [c for c in NUMERIC_COLS if c in df.columns]:",
        "            med = df[col].drop_nulls().median()",
        "            if med is not None:",
        "                df = df.with_columns(pl.col(col).fill_null(med))",
        '    if CLEANING_RECIPE.get("dedupe_rows"):',
        "        df = df.unique(maintain_order=True)",
        'print("After cleaning shape:", df.shape)',
    ]

    stats_lines = [
        "# Summary statistics & IQR fences (1.5x IQR)",
        "active_num = [c for c in NUMERIC_COLS if c in df.columns]",
        "for col in active_num:",
        "    s = df[col].drop_nulls()",
        "    if s.len() < 4:",
        "        continue",
        '    q1 = s.quantile(0.25, interpolation="linear")',
        '    q3 = s.quantile(0.75, interpolation="linear")',
        "    iqr = q3 - q1",
        "    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr",
        "    n_out = int(((df[col] < lo) | (df[col] > hi)).sum())",
        '    print(f"{col}: mean={s.mean():.4g}, median={s.median():.4g}, iqr_outliers={n_out}, fence=[{lo:.4g}, {hi:.4g}]")',
        "",
        f"RECORDED_IQR_COLS = {_py_lit(list(outliers.keys()))}",
    ]

    ml_lines = [
        "# Isolation Forest anomaly detection & KMeans clustering (max 5,000 rows, n_jobs=1)",
        "if active_num:",
        '    num_df = df.select(active_num).with_row_index("_row").drop_nulls()',
        "    if num_df.height >= 10:",
        "        if num_df.height > 5000:",
        "            num_df = num_df.sample(5000, seed=42)",
        "        X = np.nan_to_num(num_df.select(active_num).to_numpy().astype(np.float64), nan=0.0)",
        "        X_scaled = StandardScaler().fit_transform(X)",
        f"        iso = IsolationForest(contamination={contamination!r}, n_estimators=100, random_state=42, n_jobs=1)",
        "        labels = iso.fit_predict(X_scaled)",
        '        print("Isolation Forest anomalies:", int((labels == -1).sum()))',
        "        if len(active_num) >= 2:",
        f"            km = KMeans(n_clusters={k_val}, init=\"k-means++\", n_init=5, max_iter=50, random_state=42)",
        "            clusters = km.fit_predict(X_scaled)",
        '            print("KMeans cluster counts:", {int(c): int((clusters == c).sum()) for c in np.unique(clusters)})',
    ]

    return {
        "load": load_block,
        "clean": "\n".join(clean_lines),
        "stats": "\n".join(stats_lines),
        "ml": "\n".join(ml_lines),
    }


def generate_python_recipe(context: dict[str, Any]) -> str:
    """Generate a self-contained reproducible Python (.py) script."""
    sections = _build_python_sections(context)
    return "\n\n\n".join([
        sections["load"],
        sections["clean"],
        sections["stats"],
        sections["ml"],
    ]) + "\n"


def generate_notebook_recipe(context: dict[str, Any]) -> str:
    """Generate a valid nbformat v4 Jupyter notebook (.ipynb) JSON string."""
    filename = _safe_comment(context.get("filename") or "dataset.csv")
    sections = _build_python_sections(context)

    def _to_source_lines(text: str) -> list[str]:
        return [line + "\n" for line in text.splitlines()]

    def _md_cell(text: str) -> dict[str, Any]:
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": _to_source_lines(text),
        }

    def _code_cell(code: str) -> dict[str, Any]:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _to_source_lines(code),
        }

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "cells": [
            _md_cell(f"# Autolysis Reproducible Analysis — `{filename.replace('`', '')}`\n\nGenerated deterministically with **0 LLM tokens**."),
            _code_cell(sections["load"]),
            _md_cell("## 1. Data Cleaning"),
            _code_cell(sections["clean"]),
            _md_cell("## 2. Summary Statistics & IQR Outliers"),
            _code_cell(sections["stats"]),
            _md_cell("## 3. Isolation Forest & KMeans Clustering"),
            _code_cell(sections["ml"]),
        ],
    }
    return json.dumps(notebook, indent=2, ensure_ascii=False) + "\n"


def generate_sql_recipe(context: dict[str, Any]) -> str:
    """Generate a reproducible DuckDB-compatible SQL script (.sql)."""
    filename = str(context.get("filename") or "dataset.csv")
    numeric_cols = list((context.get("numeric_aggregates") or {}).keys())
    cat_cols = list((context.get("cat_aggregates") or {}).keys())
    outliers = context.get("outliers") or {}
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "csv"

    loader = {
        "parquet": f"read_parquet({_sql_str(filename)})",
        "json": f"read_json_auto({_sql_str(filename)})",
    }.get(ext, f"read_csv_auto({_sql_str(filename)})")

    lines = [
        f"-- Autolysis v2 Reproducible DuckDB SQL Recipe (0 LLM tokens)",
        f"-- Dataset: {_safe_comment(filename)}",
        "",
        f"CREATE OR REPLACE TEMP VIEW dataset AS",
        f"SELECT * FROM {loader};",
        "",
        "-- Row count",
        "SELECT COUNT(*) AS row_count FROM dataset;",
        "",
    ]

    if numeric_cols:
        lines.append("-- Numeric column summary statistics")
        selects = []
        for col in numeric_cols:
            ident = _sql_ident(col)
            selects.append(
                f"SELECT {_sql_str(col)} AS column_name, "
                f"COUNT({ident}) AS non_null_count, "
                f"COUNT(*) - COUNT({ident}) AS null_count, "
                f"AVG({ident}) AS mean_val, "
                f"MEDIAN({ident}) AS median_val, "
                f"MIN({ident}) AS min_val, "
                f"MAX({ident}) AS max_val, "
                f"QUANTILE_CONT({ident}, 0.25) AS q25, "
                f"QUANTILE_CONT({ident}, 0.75) AS q75 "
                f"FROM dataset"
            )
        lines.append("\nUNION ALL\n".join(selects) + ";")
        lines.append("")

    if outliers:
        lines.append("-- IQR outlier counts using recorded fences")
        for col, info in outliers.items():
            if not isinstance(info, dict):
                continue
            lo = info.get("lower_bound")
            hi = info.get("upper_bound")
            if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
                ident = _sql_ident(col)
                lines.append(
                    f"SELECT {_sql_str(col)} AS column_name, COUNT(*) AS outlier_count "
                    f"FROM dataset WHERE {ident} < {lo} OR {ident} > {hi};"
                )
        lines.append("")

    for col in cat_cols[:5]:
        ident = _sql_ident(col)
        lines.extend([
            f"-- Top 10 values for {_safe_comment(col)}",
            f"SELECT {ident} AS value, COUNT(*) AS freq",
            f"FROM dataset",
            f"GROUP BY {ident}",
            f"ORDER BY freq DESC",
            f"LIMIT 10;",
            "",
        ])

    return "\n".join(lines).rstrip() + "\n"


def generate_recipe(context: dict[str, Any], fmt: str) -> tuple[str, str, str]:
    """Return ``(content, mimetype, extension)`` for the requested format."""
    norm = (fmt or "").strip().lower()
    if norm == "py":
        return generate_python_recipe(context), "text/x-python; charset=utf-8", "py"
    if norm == "ipynb":
        return generate_notebook_recipe(context), "application/x-ipynb+json; charset=utf-8", "ipynb"
    if norm == "sql":
        return generate_sql_recipe(context), "application/sql; charset=utf-8", "sql"
    raise ValueError(f"Unsupported recipe format: {fmt!r}. Expected one of: py, ipynb, sql.")
