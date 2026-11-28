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
