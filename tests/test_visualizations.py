"""
tests/test_visualizations.py
Unit tests for smart chart generation including missing-value visualization.
"""

import polars as pl
from services.visualizations import generate_smart_charts


def test_generate_smart_charts_includes_missing_chart_when_nulls_exist():
    """Missing-value chart should be generated when dataset contains null values."""
    df = pl.DataFrame({
        "a": [1.0, 2.0, None, 4.0, 5.0],
        "b": [10.0, None, 30.0, 40.0, 50.0],
        "cat": ["x", "y", "x", None, "y"],
    })
    charts = generate_smart_charts(df)
    types = [c["type"] for c in charts]
    assert "missing_heatmap" in types


def test_generate_smart_charts_omits_missing_chart_when_no_nulls():
    """Missing-value chart should not be emitted for complete datasets."""
    df = pl.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0, 5.0],
        "b": [10.0, 20.0, 30.0, 40.0, 50.0],
    })
    charts = generate_smart_charts(df)
    types = [c["type"] for c in charts]
    assert "missing_heatmap" not in types


def test_generate_smart_charts_preserves_anomaly_indices_when_sampling_polars():
    """Pre-sampling large Polars frames keeps original row indices for anomaly highlights."""
    n = 1500
    df = pl.DataFrame({
        "a": [float(i) for i in range(n)],
        "b": [float(i * 2) for i in range(n)],
    })
    sampled_idx = df.with_row_index("_idx").sample(1000, seed=42)["_idx"].to_list()
    target_idx = next(i for i in sampled_idx if i >= 1000)

    charts = generate_smart_charts(df, anomaly_data={"anomaly_indices": [target_idx]})
    anom_chart = next(c for c in charts if c["type"] == "anomaly_scatter")
    anom_trace = next(t for t in anom_chart["figure"]["data"] if "Anomalies" in t.get("name", ""))
    assert anom_trace["name"] == "Anomalies (1)"
    assert anom_trace["x"] == [float(target_idx)]
