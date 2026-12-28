"""
tests/test_analysis.py
Unit tests for the Polars-powered analysis service.
"""

import pytest
import polars as pl
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from services.analysis import (
    detect_outliers_iqr,
    detect_anomalies_ml,
    perform_clustering,
    get_column_info,
    build_analysis_context,
    _numeric_cols,
)


@pytest.fixture
def sample_df() -> pl.DataFrame:
    rng = np.random.RandomState(42)
    df = pl.DataFrame({
        'age':      rng.randint(18, 80, 200).astype(float).tolist(),
        'salary':   rng.normal(60000, 15000, 200).tolist(),
        'score':    rng.uniform(0, 100, 200).tolist(),
        'category': rng.choice(['A', 'B', 'C'], 200).tolist(),
        'name':     [f'Person_{i}' for i in range(200)],
    })
    # Inject outliers at row 0 and 1
    df = df.with_columns([
        pl.when(pl.int_range(pl.len()).over(pl.lit(1)) == pl.lit(0))
         .then(pl.lit(999_999.0))
         .otherwise(pl.col('salary'))
         .alias('salary')
    ])
    return df


@pytest.fixture
def sample_df_simple() -> pl.DataFrame:
    """Simpler fixture: avoids complex windowing, just set values via concat."""
    rng = np.random.RandomState(42)
    salaries = rng.normal(60000, 15000, 200).tolist()
    salaries[0] = 999_999.0
    salaries[1] = -5_000.0
    return pl.DataFrame({
        'age':      rng.randint(18, 80, 200).astype(float).tolist(),
        'salary':   salaries,
        'score':    rng.uniform(0, 100, 200).tolist(),
        'category': rng.choice(['A', 'B', 'C'], 200).tolist(),
        'name':     [f'Person_{i}' for i in range(200)],
    })


def test_detect_outliers_iqr(sample_df_simple):
    result = detect_outliers_iqr(sample_df_simple)
    assert 'salary' in result
    assert result['salary']['count'] >= 1
    assert 0 < result['salary']['percentage'] < 10


def test_detect_anomalies_ml(sample_df_simple):
    result = detect_anomalies_ml(sample_df_simple)
    assert 'anomaly_count' in result
    assert result['anomaly_count'] > 0
    assert 'anomaly_indices' in result
    assert isinstance(result['anomaly_pct'], float)


def test_perform_clustering(sample_df_simple):
    result = perform_clustering(sample_df_simple)
    assert 'k' in result
    assert 2 <= result['k'] <= 6
    assert 'cluster_sizes' in result
    assert sum(result['cluster_sizes'].values()) <= sample_df_simple.height


def test_get_column_info(sample_df_simple):
    info = get_column_info(sample_df_simple)
    assert 'age' in info
    assert info['age']['is_numeric'] is True
    assert info['category']['is_numeric'] is False
    assert 'top_values' in info['category']
    assert info['age']['n_missing'] == 0


def test_clustering_insufficient_cols():
    df = pl.DataFrame({'a': list(range(20))})
    result = perform_clustering(df)
    assert 'error' in result


def test_anomaly_insufficient_data():
    df = pl.DataFrame({'a': list(range(5)), 'b': list(range(5))})
    result = detect_anomalies_ml(df)
    assert 'error' in result


def test_anomaly_indices_keep_original_rows_after_null_filtering():
    """Anomaly chart indexes must refer to the uploaded frame, not a filtered frame."""
    df = pl.DataFrame({
        'a': [None] + list(range(1, 31)),
        'b': [None] + list(range(1, 31)),
    })
    result = detect_anomalies_ml(df)
    assert 'anomaly_indices' in result
    assert all(0 <= index < df.height for index in result['anomaly_indices'])
    assert 0 not in result['anomaly_indices']


def test_build_analysis_context(sample_df_simple):
    col_info  = get_column_info(sample_df_simple)
    outliers  = detect_outliers_iqr(sample_df_simple)
    anomalies = detect_anomalies_ml(sample_df_simple)
    clustering = perform_clustering(sample_df_simple)
    ctx = build_analysis_context(
        sample_df_simple, col_info, outliers, anomalies, clustering, 'test.csv'
    )
    assert ctx['filename'] == 'test.csv'
    assert ctx['shape']['rows'] == 200
    assert ctx['shape']['cols'] == 5
    assert 'age' in ctx['columns']


def test_numeric_cols(sample_df_simple):
    cols = _numeric_cols(sample_df_simple)
    assert 'age' in cols
    assert 'salary' in cols
    assert 'category' not in cols
    assert 'name' not in cols


def test_isolation_forest_caps_n_jobs_to_one(sample_df_simple):
    """Render 512 MB safety: IsolationForest must run single-threaded (n_jobs=1)."""
    from unittest.mock import patch
    from services import analysis

    orig_iso = analysis.IsolationForest
    captured = {}

    def _spy_iso(*args, **kwargs):
        captured.update(kwargs)
        return orig_iso(*args, **kwargs)

    with patch("services.analysis.IsolationForest", side_effect=_spy_iso):
        res = detect_anomalies_ml(sample_df_simple)

    assert captured.get("n_jobs") == 1
    assert "anomaly_count" in res


def test_kmeans_returns_deterministic_sklearn_parity():
    """Memory-safe sklearn KMeans preserves (centroids, labels, inertia) contract."""
    from services.analysis import _kmeans

    X = np.array([
        [0.0, 0.0], [0.1, 0.2], [0.2, 0.1],
        [10.0, 10.0], [10.1, 9.9], [9.8, 10.2],
    ])
    c1, l1, i1 = _kmeans(X, k=2)
    c2, l2, i2 = _kmeans(X, k=2)
    assert c1.shape == (2, 2)
    assert len(l1) == 6
    assert l1 == l2
    assert i1 == pytest.approx(i2)
    assert l1[0] == l1[1] == l1[2]
    assert l1[3] == l1[4] == l1[5]
    assert l1[0] != l1[3]


def test_preview_excel_sheet_streams_and_blocks_bombs(tmp_path, monkeypatch):
    """preview_excel_sheet streams bounded rows and rejects invalid/oversized XLSX archives."""
    import io
    import openpyxl
    from services.analysis import preview_excel_sheet
    from services import analysis
    from app import app

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Big"
    ws.append(["id", "val"])
    for i in range(80):
        ws.append([i, f"row_{i}"])
    path = tmp_path / "big.xlsx"
    wb.save(path)

    preview = preview_excel_sheet(str(path), max_rows=50)
    assert preview["sheets"] == ["Big"]
    assert preview["columns"] == ["id", "val"]
    assert len(preview["rows"]) == 50

    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"not a zip archive")
    with pytest.raises(ValueError, match="valid XLSX"):
        preview_excel_sheet(str(bad))

    monkeypatch.setattr(analysis, "MAX_XLSX_UNCOMPRESSED_BYTES", 10)
    with pytest.raises(ValueError, match="memory limit"):
        preview_excel_sheet(str(path))

    # Endpoint enforces MAX_XLSX_PREVIEW_MB cleanly with 413
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    monkeypatch.setenv("MAX_XLSX_PREVIEW_MB", "1")
    oversized = b"PK\x03\x04" + b"\x00" * (1024 * 1024 + 50)
    res = app.test_client().post(
        "/preview/xlsx",
        data={"file": (io.BytesIO(oversized), "huge.xlsx")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 413
