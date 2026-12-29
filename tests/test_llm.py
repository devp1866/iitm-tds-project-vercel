import os
import pytest
from unittest.mock import patch, MagicMock
from services.llm import (
    _get_client,
    _fmt_num,
    build_safe_llm_payload,
    get_llm_config,
    generate_story,
    chat_with_data,
    chat_with_data_stream,
    analyze_column,
)


def test_get_client_missing_key():
    """Ensure client creation raises EnvironmentError when key missing."""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(EnvironmentError, match="GOOGLE_API_KEY"):
            _get_client()


def test_get_client_with_key():
    """Ensure _get_client returns a client object when GOOGLE_API_KEY is set."""
    with patch.dict(os.environ, {"GOOGLE_API_KEY": "fake-key-for-test"}):
        with patch("services.llm.genai.Client") as mock_client_cls:
            mock_client_cls.return_value = MagicMock()
            client = _get_client()
            mock_client_cls.assert_called_once_with(api_key="fake-key-for-test")
            assert client is not None


def test_fmt_num():
    """Test number formatting utility."""
    assert _fmt_num(None) == "N/A"
    assert _fmt_num(10) == "10"
    assert _fmt_num(1500000.0) == "1,500,000"
    assert _fmt_num(2500.55) == "2,500.55"
    assert _fmt_num(0.000123) == "0.000123"


def test_chat_with_data_calls_gemini():
    """Test chat_with_data calls generate_content and returns text."""
    mock_response = MagicMock()
    mock_response.text = "This is a Gemini response"

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    context = {
        "filename": "test.csv",
        "shape": {"rows": 100, "cols": 5},
        "columns": ["a", "b", "c"],
        "numeric_aggregates": {},
        "cat_aggregates": {},
    }
    messages = [{"role": "user", "content": "What is this dataset?"}]

    with patch.dict(os.environ, {"GOOGLE_API_KEY": "fake-key-for-test"}):
        with patch("services.llm._get_client", return_value=mock_client):
            response = chat_with_data(context, messages)
            assert response == "This is a Gemini response"
            mock_client.models.generate_content.assert_called_once()
            call_kwargs = mock_client.models.generate_content.call_args[1]
            assert call_kwargs["model"] == "gemini-3.5-flash-lite"


def test_chat_with_data_stream():
    """Test streaming chat yields tokens from generate_content_stream."""
    def _fake_stream(*args, **kwargs):
        chunks = []
        for text in ["Hello", " world", "!"]:
            chunk = MagicMock()
            chunk.text = text
            chunks.append(chunk)
        return iter(chunks)

    mock_client = MagicMock()
    mock_client.models.generate_content_stream.side_effect = _fake_stream

    context = {
        "filename": "test.csv",
        "columns": [],
        "numeric_aggregates": {},
        "cat_aggregates": {},
    }
    messages = [{"role": "user", "content": "Hi"}]

    with patch.dict(os.environ, {"GOOGLE_API_KEY": "fake-key-for-test"}):
        with patch("services.llm._get_client", return_value=mock_client):
            tokens = list(chat_with_data_stream(context, messages))
            assert tokens == ["Hello", " world", "!"]
            mock_client.models.generate_content_stream.assert_called_once()


def test_get_client_vertex_ai_backend():
    """Vertex AI backend validates project/location and initializes vertexai=True."""
    with patch.dict(os.environ, {"GEMINI_BACKEND": "vertex"}, clear=True):
        with pytest.raises(EnvironmentError, match="GOOGLE_CLOUD_PROJECT"):
            _get_client()

    with patch.dict(
        os.environ,
        {"GEMINI_BACKEND": "vertex", "GOOGLE_CLOUD_PROJECT": "proj-123"},
        clear=True,
    ):
        with pytest.raises(EnvironmentError, match="GOOGLE_CLOUD_LOCATION"):
            _get_client()

    with patch.dict(
        os.environ,
        {
            "GEMINI_BACKEND": "vertex",
            "GOOGLE_CLOUD_PROJECT": "proj-123",
            "GOOGLE_CLOUD_LOCATION": "global",
        },
        clear=True,
    ):
        with patch("services.llm.genai.Client") as mock_client_cls:
            mock_client_cls.return_value = MagicMock()
            client = _get_client()
            mock_client_cls.assert_called_once_with(
                vertexai=True, project="proj-123", location="global"
            )
            assert client is not None


def test_get_client_invalid_backend():
    """Invalid GEMINI_BACKEND fails loudly."""
    with patch.dict(os.environ, {"GEMINI_BACKEND": "unknown_backend"}, clear=True):
        with pytest.raises(EnvironmentError, match="Unsupported GEMINI_BACKEND"):
            _get_client()
        assert get_llm_config()["backend"] == "invalid"


def test_build_safe_llm_payload_strips_raw_rows_and_unknown_keys():
    """Allowlist strictly strips top_anomalies, indices, scores, df_parquet, column_info, unknown keys."""
    canary = "CANARY_RAW_ROW_SECRET_999"
    dirty_context = {
        "filename": "orders.csv",
        "shape": {"rows": 100, "cols": 3, "raw_preview": canary},
        "columns": ["revenue", "region"],
        "dtypes": {"revenue": "Float64", "region": "String"},
        "numeric_aggregates": {
            "revenue": {"mean": 120.5, "count": 100, "null_count": 0, "raw_sample": canary}
        },
        "cat_aggregates": {
            "region": {
                "unique_count": 2,
                "null_count": 0,
                "mode": "North",
                "top_values": {"North": 60, "South": 40},
                "extra_secret": canary,
            }
        },
        "top_correlations": [{"col1": "revenue", "col2": "seats", "correlation": 0.9, "secret": canary}],
        "segment_comparisons": [
            {
                "group_by": "region",
                "metric": "revenue",
                "groups": [{"segment": "North", "count": 60, "mean": 150.0, "secret": canary}],
            }
        ],
        "outliers": {"revenue": {"count": 2, "percentage": 2.0, "rows": [canary]}},
        "anomaly_summary": {
            "anomaly_count": 2,
            "anomaly_pct": 2.0,
            "analyzed_row_count": 100,
            "feature_columns": ["revenue"],
            "contamination_used": 0.02,
            "top_anomalies": [{"customer": canary, "ssn": "000-00-0000"}],
            "anomaly_indices": [1, 2],
            "anomaly_scores": [-0.5, -0.4],
        },
        "clustering": {"k": 2, "cluster_sizes": {0: 60, 1: 40}, "raw_rows": [canary]},
        "cleaning_report": {"rows_before": 102, "rows_after": 100, "actions": ["Removed 2 duplicates"], "raw": canary},
        "column_info": {"revenue": {"sample_secret": canary}},
        "df_parquet": canary,
        "unexpected_field": canary,
    }

    safe = build_safe_llm_payload(dirty_context)
    serialized = str(safe)
    assert canary not in serialized
    assert "top_anomalies" not in safe["anomaly_summary"]
    assert "anomaly_indices" not in safe["anomaly_summary"]
    assert "anomaly_scores" not in safe["anomaly_summary"]
    assert "column_info" not in safe
    assert "df_parquet" not in safe
    assert "unexpected_field" not in safe
    assert safe["anomaly_summary"]["anomaly_count"] == 2
    assert safe["numeric_aggregates"]["revenue"]["mean"] == 120.5


def test_canary_never_reaches_gemini_story_chat_or_column_prompts():
    """Verify canary raw rows in top_anomalies/df_parquet never appear in prompts sent to Gemini."""
    canary = "CANARY_NO_LEAK_ROW_XYZ"
    context = {
        "filename": "sales.csv",
        "shape": {"rows": 50, "cols": 2},
        "columns": ["revenue", "region"],
        "dtypes": {"revenue": "Float64", "region": "String"},
        "numeric_aggregates": {
            "revenue": {"count": 50, "mean": 100.0, "median": 95.0, "std": 10.0, "min": 10.0, "max": 200.0, "null_count": 0, "skewness": 0.1}
        },
        "cat_aggregates": {
            "region": {"unique_count": 2, "null_count": 0, "mode": "North", "top_values": {"North": 30, "South": 20}}
        },
        "top_correlations": [],
        "segment_comparisons": [],
        "outliers": {},
        "anomaly_summary": {
            "anomaly_count": 1,
            "anomaly_pct": 2.0,
            "top_anomalies": [{"email": canary, "amount": 999999}],
        },
        "clustering": {"k": 2, "cluster_sizes": {0: 30, 1: 20}},
        "column_info": {"revenue": {"secret": canary}},
        "df_parquet": canary,
        "extra": canary,
    }

    captured_prompts = []

    def _capture_generate(*args, **kwargs):
        captured_prompts.append(str(kwargs.get("contents", "")))
        resp = MagicMock()
        resp.text = "## Executive Summary\n- [revenue: mean=100, n=50, nulls=0]\n\n## Key Statistics & Patterns\n" + ("x" * 100)
        return resp

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = _capture_generate

    with patch("services.llm._get_client", return_value=mock_client), \
         patch("services.llm._cache_get", return_value=None), \
         patch("services.llm._cache_set"):
        generate_story(context, bypass_cache=True)
        chat_with_data(context, [{"role": "user", "content": "Summarize revenue."}])
        analyze_column(context, "revenue")

    assert len(captured_prompts) == 3
    for prompt_dump in captured_prompts:
        assert canary not in prompt_dump
    # Ensure synthesized column info still carries aggregate stats into analyze_column
    assert "mean=100" in captured_prompts[2]
    assert "Float64" in captured_prompts[2]


def test_is_paid_zero_training_tier_all_combinations(monkeypatch):
    """Verify all 4 combinations of GEMINI_BACKEND x GEMINI_PAID_TIER."""
    from services.llm import get_llm_config, is_paid_zero_training_tier

    monkeypatch.setenv("GEMINI_BACKEND", "aistudio")
    monkeypatch.setenv("GEMINI_PAID_TIER", "false")
    assert is_paid_zero_training_tier() is False
    cfg = get_llm_config()
    assert cfg["paid_zero_training_tier"] is False
    assert "Free Tier" in cfg["ai_tier_label"]

    monkeypatch.setenv("GEMINI_PAID_TIER", "true")
    assert is_paid_zero_training_tier() is True
    cfg = get_llm_config()
    assert cfg["paid_zero_training_tier"] is True
    assert "Paid Tier" in cfg["ai_tier_label"]

    monkeypatch.setenv("GEMINI_BACKEND", "vertex")
    monkeypatch.setenv("GEMINI_PAID_TIER", "false")
    assert is_paid_zero_training_tier() is True
    cfg = get_llm_config()
    assert cfg["paid_zero_training_tier"] is True
    assert "Vertex AI" in cfg["ai_tier_label"]

    monkeypatch.setenv("GEMINI_PAID_TIER", "true")
    assert is_paid_zero_training_tier() is True

    monkeypatch.setenv("GEMINI_BACKEND", "bogus")
    assert is_paid_zero_training_tier() is False
    assert get_llm_config()["backend"] == "invalid"
