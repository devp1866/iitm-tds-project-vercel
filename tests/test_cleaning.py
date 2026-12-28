import io
import json
import pytest
import polars as pl

from app import app
from services.cleaning import auto_clean, parse_cleaning_recipe, DEFAULT_CLEANING_RECIPE


def test_auto_clean_handles_empty_dataframe():
    df = pl.DataFrame({"value": pl.Series([], dtype=pl.Float64)})
    cleaned, report = auto_clean(df)

    assert cleaned.height == 0
    assert report["rows_before"] == 0
    assert report["rows_after"] == 0
    assert report["recipe"] == DEFAULT_CLEANING_RECIPE


def test_parse_cleaning_recipe_validates_and_ignores_unknown_keys():
    parsed = parse_cleaning_recipe(json.dumps({
        "drop_high_null_cols": False,
        "null_threshold": 0.6,
        "trim_whitespace": True,
        "unknown_extra": "ignored",
    }))
    assert parsed["drop_high_null_cols"] is False
    assert parsed["null_threshold"] == 0.6
    assert parsed["trim_whitespace"] is True
    assert "unknown_extra" not in parsed

    with pytest.raises(ValueError, match="Invalid cleaning_recipe JSON"):
        parse_cleaning_recipe("{not valid json")
    with pytest.raises(ValueError, match="boolean"):
        parse_cleaning_recipe({"dedupe_rows": "yes"})
    with pytest.raises(ValueError, match="between 0.1 and 1.0"):
        parse_cleaning_recipe({"null_threshold": 0.01})
    with pytest.raises(ValueError, match="between 0.1 and 1.0"):
        parse_cleaning_recipe({"null_threshold": True})


def test_auto_clean_all_six_toggleable_rules_and_diff_stats():
    df = pl.DataFrame({
        "mostly_null": [None, None, None, None, "x"],  # 80% null
        "name": ["  Alice ", "Bob", "  ", "Bob", "  Alice "],
        "amount": ["1,000", "2000", None, "2000", "1,000"],
        "created_at": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-02", "2026-01-01"],
    })

    # Disable all rules -> untouched frame
    no_op_recipe = {k: False for k in DEFAULT_CLEANING_RECIPE if k != "null_threshold"}
    untouched, rep_none = auto_clean(df, recipe=no_op_recipe)
    assert untouched.shape == df.shape
    assert rep_none["actions"] == []
    assert all(not r["enabled"] for r in rep_none["rule_results"])

    # Enable all rules with custom threshold 0.75 (drops mostly_null at 80%)
    full_recipe = {**DEFAULT_CLEANING_RECIPE, "null_threshold": 0.75}
    cleaned, rep = auto_clean(df, recipe=full_recipe)
    assert "mostly_null" not in cleaned.columns
    assert cleaned["name"].to_list()[0] == "Alice"
    assert cleaned["name"].to_list()[2] is None  # whitespace-only normalized to null
    assert cleaned["amount"].dtype == pl.Float64
    assert cleaned["amount"].null_count() == 0
    assert cleaned["created_at"].dtype == pl.Date
    assert rep["duplicates_removed"] == 2
    assert cleaned.height == 3
    assert len(rep["rule_results"]) == 6

    # Idempotency: re-running yields no additional row/col changes
    cleaned2, rep2 = auto_clean(cleaned, recipe=full_recipe)
    assert cleaned2.shape == cleaned.shape
    assert rep2["duplicates_removed"] == 0
    assert rep2["dropped_columns"] == []


def test_submit_rejects_invalid_cleaning_recipe_json(monkeypatch):
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    res = app.test_client().post(
        "/submit",
        data={
            "file": (io.BytesIO(b"a,b\n1,2\n"), "test.csv"),
            "enable_cleaning": "true",
            "cleaning_recipe": '{"null_threshold": 99}',
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    assert "null_threshold" in res.get_json()["error"]
