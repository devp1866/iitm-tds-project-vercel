"""
services/analysis.py — Autolysis v2
Core data analysis service. Uses Polars for ultra-fast I/O and aggregation (5-50x faster
than Pandas). ML layers (IsolationForest, KMeans) use NumPy/scikit-learn at the boundary.

Architecture:
  read_dataset()     → polars.DataFrame
  get_column_info()  → dict  (Polars native)
  detect_outliers_iqr()   → dict (Polars quantile)
  detect_anomalies_ml()   → dict (Polars → NumPy → sklearn)
  perform_clustering()    → dict (Polars → NumPy → sklearn)
  build_analysis_context()→ dict (Polars native aggregation)
"""

import os
import json
import numpy as np
import polars as pl
import structlog
from charset_normalizer import detect
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

logger = structlog.get_logger()

MAX_ROWS = 100_000   # Safety limit for very large files
ML_SAMPLE = 5_000   # Max rows fed to sklearn (speed + memory)


# ─────────────────────────────────────────────────────────────────────────────
# FILE READING  (Polars — multi-threaded, SIMD-accelerated)
# ─────────────────────────────────────────────────────────────────────────────

def read_dataset(file_path: str, file_type: str = None) -> pl.DataFrame:
    """
    Read a CSV into a Polars DataFrame.
    Detects encoding, truncates at MAX_ROWS, logs shape.
    """
    ext = file_type or os.path.splitext(file_path)[1].lower().lstrip(".")
    if ext != "csv":
        raise ValueError(f"Unsupported file format: .{ext}. Only CSV is supported.")

    encoding = _detect_encoding(file_path)

    try:
        df = pl.read_csv(
            file_path,
            encoding=encoding,
            infer_schema_length=2000,      # Sample more rows for type detection
            try_parse_dates=True,          # Auto-parse ISO date strings
            ignore_errors=True,            # Skip malformed rows gracefully
            truncate_ragged_lines=True,
            n_rows=MAX_ROWS,
        )
    except Exception as e:
        logger.error("read_dataset_failed", ext=ext, error=str(e))
        raise ValueError(f"Failed to read CSV: {e}") from e

    if df.height == 0 or df.width == 0:
        raise ValueError("CSV must contain a header and at least one data row.")

    logger.info("dataset_read", rows=df.height, cols=df.width, encoding=encoding)
    return df


def _detect_encoding(file_path: str) -> str:
    """Detect file encoding using charset-normalizer, fall back gracefully."""
    with open(file_path, "rb") as f:
        raw = f.read(100_000)
    result = detect(raw)
    encoding = result.get("encoding") or "utf-8"
    # Map python charset-normalizer names to Polars-accepted names
    enc_map = {"ascii": "utf-8", "windows-1252": "cp1252"}
    return enc_map.get(encoding.lower(), encoding)


# ─────────────────────────────────────────────────────────────────────────────
# STATISTICAL ANALYSIS  (Polars native — no Pandas)
# ─────────────────────────────────────────────────────────────────────────────

def get_column_info(df: pl.DataFrame) -> dict:
    """Return rich metadata about each column using Polars native ops."""
    info = {}
    total_rows = df.height

    for col in df.columns:
        series = df[col]
        dtype = str(series.dtype)
        is_numeric = series.dtype in (
            pl.Int8, pl.Int16, pl.Int32, pl.Int64,
            pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
            pl.Float32, pl.Float64,
        )
        is_datetime = series.dtype in (pl.Date, pl.Datetime, pl.Duration)
        n_null = series.null_count()
        n_unique = series.n_unique()

        entry = {
            "dtype": dtype,
            "is_numeric": is_numeric,
            "is_datetime": is_datetime,
            "n_unique": int(n_unique),
            "n_missing": int(n_null),
            "pct_missing": round(n_null / total_rows * 100, 2) if total_rows else 0,
        }

        if is_numeric:
            s_drop = series.drop_nulls()
            entry.update({
                "mean":   _sfloat(s_drop.mean()),
                "std":    _sfloat(s_drop.std()),
                "min":    _sfloat(s_drop.min()),
                "max":    _sfloat(s_drop.max()),
                "q25":    _sfloat(s_drop.quantile(0.25, interpolation="linear")),
                "median": _sfloat(s_drop.median()),
                "q75":    _sfloat(s_drop.quantile(0.75, interpolation="linear")),
            })
        elif not is_datetime and n_unique <= 100:
            vc = (
                df.group_by(col)
                .agg(pl.len().alias("cnt"))
                .sort("cnt", descending=True)
                .head(10)
            )
            entry["top_values"] = {
                str(row[col]): int(row["cnt"])
                for row in vc.to_dicts()
                if row[col] is not None
            }

        info[col] = entry

    return info


def detect_outliers_iqr(df: pl.DataFrame) -> dict:
    """IQR-based outlier detection for every numeric column (Polars quantile)."""
    numeric_cols = _numeric_cols(df)
    summary = {}

    for col in numeric_cols:
        s = df[col].drop_nulls()
        if s.len() < 4:
            continue
        q1 = s.quantile(0.25, interpolation="linear")
        q3 = s.quantile(0.75, interpolation="linear")
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo = q1 - 1.5 * iqr
        hi = q3 + 1.5 * iqr
        mask = (df[col] < lo) | (df[col] > hi)
        count = int(mask.sum())
        if count > 0:
            outlier_vals = df.filter(mask)[col].drop_nulls()
            summary[col] = {
                "count": count,
                "percentage": round(count / df.height * 100, 2),
                "lower_bound": _sfloat(lo),
                "upper_bound": _sfloat(hi),
                "min_outlier": _sfloat(outlier_vals.min()),
                "max_outlier": _sfloat(outlier_vals.max()),
            }

    return summary


def detect_anomalies_ml(df: pl.DataFrame) -> dict:
    """
    Isolation Forest anomaly detection on all numeric columns.
    Converts Polars → NumPy at the ML boundary for scikit-learn compatibility.
    """
    numeric_cols = _numeric_cols(df)
    if not numeric_cols:
        return {"error": "No numeric columns for anomaly detection."}

    # Keep the original row number while dropping incomplete rows. Without
    # this mapping, anomaly indexes refer to the filtered/sample frame and the
    # chart highlights the wrong rows whenever nulls are present.
    num_df = (
        df.select(numeric_cols)
        .with_row_index("_source_index")
        .drop_nulls()
    )
    if num_df.height < 10:
        return {"error": "Insufficient data rows for anomaly detection (need ≥10)."}

    # Sample for speed
    if num_df.height > ML_SAMPLE:
        num_df = num_df.sample(ML_SAMPLE, seed=42)

    X = num_df.select(numeric_cols).to_numpy().astype(np.float64)

    # Fill any remaining NaN (Polars drop_nulls leaves none, but safety net)
    X = np.nan_to_num(X, nan=0.0)

    try:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        contamination = min(0.05, max(0.01, 10 / len(X_scaled)))
        iso = IsolationForest(
            contamination=contamination,
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        )
        labels = iso.fit_predict(X_scaled)
        scores = iso.decision_function(X_scaled)

        anomaly_mask = labels == -1
        anomaly_indices = num_df["_source_index"].filter(
            pl.Series(anomaly_mask)
        ).to_list()
        anomaly_count = int(anomaly_mask.sum())

        # Top 5 most extreme anomalies (lowest score = most anomalous)
        top_anomalies = []
        if anomaly_count > 0:
            # Get only rows marked as anomalies
            anomaly_filtered = num_df.filter(pl.Series("_anom", anomaly_mask)).drop("_source_index")
            # Sort by anomaly score ascending (most anomalous first)
            anom_scores_subset = scores[anomaly_mask]
            sort_idx = np.argsort(anom_scores_subset)[:5]
            # Use Polars row selection by integer index
            top_anomalies = anomaly_filtered[sort_idx.tolist()].to_dicts()

        return {
            "anomaly_indices": anomaly_indices,
            "anomaly_scores": scores.tolist(),
            "anomaly_count": anomaly_count,
            "anomaly_pct": round(anomaly_count / len(X_scaled) * 100, 2),
            "analyzed_row_count": len(X_scaled),
            "feature_columns": numeric_cols,
            "contamination_used": round(contamination, 4),
            "top_anomalies": top_anomalies,
        }
    except Exception as e:
        logger.error("anomaly_detection_failed", error=str(e))
        return {"error": f"Anomaly detection failed: {e}"}


def perform_clustering(df: pl.DataFrame) -> dict:
    """
    KMeans clustering with elbow method to auto-select k (2–6).
    Polars → NumPy at the boundary.
    """
    numeric_cols = _numeric_cols(df)
    if len(numeric_cols) < 2:
        return {"error": "Need ≥2 numerical columns for clustering."}

    num_df = df.select(numeric_cols).drop_nulls()
    if num_df.height < 10:
        return {"error": "Insufficient rows for clustering (need ≥10)."}

    if num_df.height > ML_SAMPLE:
        num_df = num_df.sample(ML_SAMPLE, seed=42)

    X = StandardScaler().fit_transform(num_df.to_numpy().astype(np.float64))

    try:
        max_k = min(6, num_df.height // 3)
        if max_k < 2:
            return {"error": "Too few data points for meaningful clustering."}

        best_k, best_inertia_drop = 3, 0.0
        centroids_list, inertias = [], []

        for k in range(2, max_k + 1):
            cents, lbls, inertia = _kmeans(X, k)
            inertias.append(inertia)
            centroids_list.append((k, cents, lbls))

        for i in range(1, len(inertias)):
            drop = (inertias[i - 1] - inertias[i]) / (inertias[i - 1] + 1e-8)
            if drop > best_inertia_drop:
                best_inertia_drop = drop
                best_k = i + 2

        _, _, best_labels = centroids_list[best_k - 2]
        labels_series = pl.Series("Cluster", best_labels)
        clustered = num_df.with_columns(labels_series)
        cluster_means = (
            clustered.group_by("Cluster")
            .agg([pl.col(c).mean().alias(c) for c in numeric_cols])
            .sort("Cluster")
        )
        cluster_sizes = {
            int(row["Cluster"]): int(row["count"])
            for row in clustered.group_by("Cluster")
            .agg(pl.len().alias("count"))
            .to_dicts()
        }

        return {
            "k": best_k,
            "cluster_sizes": cluster_sizes,
            "cluster_means": json.loads(cluster_means.write_json()),
            "inertias": inertias,
        }
    except Exception as e:
        logger.error("clustering_failed", error=str(e))
        return {"error": f"Clustering failed: {e}"}


def _kmeans(X: np.ndarray, k: int, max_iter: int = 50):
    """Lightweight NumPy KMeans. Returns (centroids, labels, inertia)."""
    rng = np.random.RandomState(42)
    idx = rng.choice(len(X), k, replace=False)
    centroids = X[idx].copy()
    for _ in range(max_iter):
        dists = np.linalg.norm(X[:, None] - centroids[None], axis=2)
        labels = np.argmin(dists, axis=1)
        new_c = np.array([
            X[labels == i].mean(axis=0) if (labels == i).any() else centroids[i]
            for i in range(k)
        ])
        if np.allclose(centroids, new_c, atol=1e-6):
            break
        centroids = new_c
    dists = np.linalg.norm(X[:, None] - centroids[None], axis=2)
    return centroids, labels.tolist(), float(np.min(dists, axis=1).sum())


# ─────────────────────────────────────────────────────────────────────────────
# CONTEXT BUILDER  (for LLM + chat)
# ─────────────────────────────────────────────────────────────────────────────

def build_analysis_context(
    df: pl.DataFrame,
    column_info: dict,
    outliers: dict,
    anomalies: dict,
    clustering: dict,
    filename: str,
) -> dict:
    """
    Build a rich, LLM-queryable context dict with ACTUAL computed values.
    All aggregations use Polars native expressions for speed.
    """
    numeric_cols = _numeric_cols(df)

    # ── Numeric aggregates ──────────────────────────────────────────────────
    numeric_aggregates = {}
    for col in numeric_cols:
        s = df[col].drop_nulls()
        if s.len() == 0:
            continue
        numeric_aggregates[col] = {
            "sum":      _sfloat(s.sum()),
            "mean":     _sfloat(s.mean()),
            "median":   _sfloat(s.median()),
            "std":      _sfloat(s.std()),
            "min":      _sfloat(s.min()),
            "max":      _sfloat(s.max()),
            "count":    int(s.len()),
            "null_count": int(df[col].null_count()),
            "q25":      _sfloat(s.quantile(0.25, interpolation="linear")),
            "q75":      _sfloat(s.quantile(0.75, interpolation="linear")),
            "skewness": _sfloat(s.skew()),
        }

    # ── Categorical aggregates ──────────────────────────────────────────────
    cat_cols = [
        c for c in df.columns
        if df[c].dtype == pl.Utf8 or df[c].dtype == pl.Categorical
    ]
    cat_aggregates = {}
    for col in cat_cols[:15]:
        vc = (
            df.group_by(col)
            .agg(pl.len().alias("cnt"))
            .sort("cnt", descending=True)
            .head(10)
        )
        top_values = {
            str(row[col]): int(row["cnt"])
            for row in vc.to_dicts()
            if row[col] is not None
        }
        mode_val = vc[col][0] if vc.height > 0 else None
        cat_aggregates[col] = {
            "unique_count": int(df[col].n_unique()),
            "null_count":   int(df[col].null_count()),
            "top_values":   top_values,
            "mode":         str(mode_val) if mode_val is not None else None,
        }

    # ── Pairwise correlations (top 15 strongest) ────────────────────────────
    top_correlations = []
    if len(numeric_cols) >= 2:
        # Use Polars native pearson correlation
        pairs = []
        for i, c1 in enumerate(numeric_cols):
            for c2 in numeric_cols[i + 1:]:
                try:
                    val = df.select(
                        pl.pearson_corr(c1, c2).alias("r")
                    )["r"][0]
                    if val is not None and not (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
                        pairs.append((abs(val), float(val), c1, c2))
                except Exception:
                    pass
        pairs.sort(reverse=True)
        top_correlations = [
            {"col1": c1, "col2": c2, "correlation": round(v, 6)}
            for _, v, c1, c2 in pairs[:15]
        ]

    return {
        "filename": filename,
        "shape": {"rows": df.height, "cols": df.width},
        "columns": df.columns,
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "numeric_aggregates": numeric_aggregates,
        "cat_aggregates": cat_aggregates,
        "top_correlations": top_correlations,
        "column_info": column_info,
        "outliers": outliers,
        "anomaly_summary": {
            k: v for k, v in anomalies.items()
            if k not in ("anomaly_indices", "anomaly_scores")
        },
        "clustering": clustering,
    }


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _numeric_cols(df: pl.DataFrame) -> list[str]:
    """Return names of all numeric (integer + float) columns."""
    return [
        c for c in df.columns
        if df[c].dtype in (
            pl.Int8, pl.Int16, pl.Int32, pl.Int64,
            pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
            pl.Float32, pl.Float64,
        )
    ]


def _sfloat(val) -> float | None:
    """Safe float: returns None for NaN/Inf/None so JSON stays valid."""
    if val is None:
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 6)
    except Exception:
        return None


def json_serializer(obj):
    """Custom JSON serializer for numpy types. NaN/Inf → None (JSON null)."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Type {type(obj)} not serializable")
