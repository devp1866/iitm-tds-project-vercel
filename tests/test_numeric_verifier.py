"""Phase 4 tests for services/numeric_verifier.py and generate_story() retry/annotation."""

import types
from unittest.mock import MagicMock

import services.llm as llm_svc
from services.metrics import get_metrics_snapshot
from services.numeric_verifier import (
    annotate_unverified_story,
    parse_flexible_number,
    verify_story_claims,
)


def _sample_payload():
    return {
        "filename": "sales.csv",
        "shape": {"rows": 100, "cols": 3},
        "columns": ["revenue", "cost", "region"],
        "numeric_aggregates": {
            "revenue": {"count": 100, "mean": 1500000.2, "median": 1200.5, "min": 10.0, "max": 5000000.0, "std": 320.4, "null_count": 2},
            "cost": {"count": 98, "mean": 450.25, "median": 410.0, "min": 50.0, "max": 900.0, "std": 100.0, "null_count": 2},
        },
        "cat_aggregates": {},
        "top_correlations": [{"col1": "revenue", "col2": "cost", "correlation": 0.842}],
        "anomaly_summary": {"anomaly_count": 5, "anomaly_pct": 5.0},
    }


def test_parse_flexible_number_handles_us_eu_and_indian():
    assert parse_flexible_number("1,500,000.25")[0] == 1500000.25
    assert parse_flexible_number("1.234,56")[0] == 1234.56
    assert parse_flexible_number("12,50,000")[0] == 1250000.0


def test_valid_and_rounded_claims_pass():
    story = (
        "## Executive Summary\n"
        "- Dataset has 100 rows and 5 anomalies.\n"
        "- Average revenue is [revenue: mean=1,500,000, n=100, nulls=2].\n"
        "- Strong link `revenue` ↔ `cost` with r=0.84.\n"
    )
    res = verify_story_claims(story, _sample_payload())
    assert res["verified"] is True
    assert res["checked_count"] == 6
    assert res["verification_rate"] == 1.0


def test_synthetic_hallucination_is_caught_and_annotated():
    story = (
        "## Executive Summary\n"
        "- Dataset has 999 rows and 42 anomalies.\n"
        "- [revenue: mean=9,999,999, median=99.0].\n"
    )
    res = verify_story_claims(story, _sample_payload())
    assert res["verified"] is False
    assert len(res["mismatches"]) == 4
    annotated = annotate_unverified_story(story, res["mismatches"])
    assert "Unverified — check Stats tab" in annotated


def test_generate_story_retries_once_then_annotates_if_still_wrong(monkeypatch):
    bad_story = "## Executive Summary\n" + ("- [revenue: mean=99999999] is huge.\n" * 4) + "## Key Statistics\n- details"
    calls = []

    def fake_call(client, model, contents, config, stream=False):
        calls.append(str(contents))
        return types.SimpleNamespace(text=bad_story)

    before = get_metrics_snapshot()["llm"]
    monkeypatch.setattr(llm_svc, "_get_client", lambda: MagicMock())
    monkeypatch.setattr(llm_svc, "_cache_get", lambda k: None)
    monkeypatch.setattr(llm_svc, "_cache_set", lambda k, v, ex=3600: None)
    monkeypatch.setattr(llm_svc, "_call_with_retry", fake_call)

    out = llm_svc.generate_story(_sample_payload())
    after = get_metrics_snapshot()["llm"]

    assert len(calls) == 2  # initial + max 1 bounded retry
    assert "CORRECTION REQUIRED" in calls[1]
    assert "Unverified — check Stats tab" in out
    assert after["numeric_retries"] == before["numeric_retries"] + 1
    assert after["numeric_unverified"] == before["numeric_unverified"] + 1


def test_multi_column_semicolon_bracket_and_subset_row_phrases_do_not_false_flag():
    payload = {
        "filename": "sales.xlsx",
        "shape": {"rows": 30, "cols": 3},
        "columns": ["sales", "units"],
        "numeric_aggregates": {
            "sales": {"count": 30, "mean": 150.0, "median": 150.0, "min": 100.0, "max": 200.0, "std": 10.0, "null_count": 0},
            "units": {"count": 30, "mean": 7.0, "median": 7.0, "min": 5.0, "max": 9.0, "std": 1.0, "null_count": 0},
        },
        "cat_aggregates": {},
        "top_correlations": [],
        "anomaly_summary": {"anomaly_count": 2, "anomaly_pct": 6.7},
    }
    story = (
        "## Key Statistics\n"
        "- Summary [sales: median=150; units: median=7].\n"
        "- Cluster 0 contains 15 rows and Cluster 1 has 14 rows; 2 rows flagged as outliers.\n"
        "- 0 rows have missing values.\n"
        "- Total dataset has 30 rows.\n"
    )
    res = verify_story_claims(story, payload)
    assert res["verified"] is True, res["mismatches"]
    assert res["checked_count"] == 3  # sales.median, units.median, total 30 rows

    # Real hallucinated total rows claim is STILL caught (H2)!
    for bad_text in (
        "The dataset contains 999 total rows.",
        "A dataset of 999,999 rows.",
        "0 nulls. Dataset has 999,999 rows.",
        "999,999 rows were analyzed.",
        "The CSV has 0 total rows.",
    ):
        bad = verify_story_claims(bad_text, payload)
        assert bad["verified"] is False, f"Failed to catch: {bad_text}"
        assert bad["mismatches"][0]["metric"] == "rows"

    # Unrecognized metadata segment inside semicolon bracket does NOT drop prior column (M10).
    semi_bad = verify_story_claims("[sales: mean=150; note: info; median=999]", payload)
    assert semi_bad["verified"] is False
    assert semi_bad["mismatches"][0]["column"] == "sales"
    assert semi_bad["mismatches"][0]["metric"] == "median"
