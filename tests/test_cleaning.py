import polars as pl

from services.cleaning import auto_clean


def test_auto_clean_handles_empty_dataframe():
    df = pl.DataFrame({"value": pl.Series([], dtype=pl.Float64)})
    cleaned, report = auto_clean(df)

    assert cleaned.height == 0
    assert report["rows_before"] == 0
    assert report["rows_after"] == 0
