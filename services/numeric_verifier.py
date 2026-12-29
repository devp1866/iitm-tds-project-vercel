"""
services/numeric_verifier.py — Autolysis v2 (Phase 4)
Deterministic post-check verifier matching Gemini numeric claims against the
ground-truth aggregate payload from ``build_safe_llm_payload(context)``.

Uses strictly linear / non-backtracking regexes, handles US/EU/Indian number
grouping, accepts rounding precision and ±1% relative tolerance, and produces
an explicit correction prompt (max 1 retry) or visible warning annotation.
"""

from __future__ import annotations

import re
from typing import Any

# Safe non-backtracking regexes (bounded character classes, no nested quantifiers)
_INLINE_CITATION_RE = re.compile(r"\[([^\[\]:]{1,80}):\s*([^\[\]]{1,512})\]")
_KV_PAIR_RE = re.compile(
    r"\b(mean|median|min|max|std|sum|n|count|nulls|null_count)\s*=\s*([+\-]?[\d.,]+)",
    re.IGNORECASE,
)
_ROWS_CLAIM_RE = re.compile(r"\b([\d][\d.,]{0,18})\s+(?:total\s+)?rows\b", re.IGNORECASE)
_ANOMALY_CLAIM_RE = re.compile(r"\b([\d][\d.,]{0,12})\s+(?:ml\s+)?anomal(?:y|ies)\b", re.IGNORECASE)
_CORR_CLAIM_RE = re.compile(
    r"`?([A-Za-z0-9_.\-]{1,64})`?\s*(?:↔|<->|and|vs\.?)\s*`?([A-Za-z0-9_.\-]{1,64})`?[^.\n]{0,40}\br\s*=\s*([+\-]?0?\.\d{1,6}|[+\-]?1(?:\.0+)?)",
    re.IGNORECASE,
)

_METRIC_ALIASES = {
    "mean": "mean",
    "median": "median",
    "min": "min",
    "max": "max",
    "std": "std",
    "sum": "sum",
    "n": "count",
    "count": "count",
    "nulls": "null_count",
    "null_count": "null_count",
}


def parse_flexible_number(raw: str) -> tuple[float | None, int]:
    """Parse US (1,500.25), EU (1.500,25), or Indian (1,23,456.7) numbers.

    Returns ``(value, decimal_places)``.
    """
    s = str(raw or "").strip().rstrip(".,")
    if not s:
        return None, 0
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            normalized = s.replace(".", "").replace(",", ".")
        else:
            normalized = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and 1 <= len(parts[1]) <= 2 and parts[0].lstrip("+-").isdigit():
            normalized = s.replace(",", ".")
        elif all(p.isdigit() for p in parts):
            normalized = s.replace(",", "")
        else:
            return None, 0
    else:
        normalized = s

    try:
        val = float(normalized)
    except ValueError:
        return None, 0
    decimals = len(normalized.split(".")[1]) if "." in normalized else 0
    return val, decimals


def _within_tolerance(stated: float, expected: float, decimals: int, tolerance_pct: float) -> bool:
    if expected == 0.0:
        return abs(stated) <= max(0.5 * (10 ** (-decimals)), 1e-6)
    rel_tol = max(0.0, float(tolerance_pct)) * abs(expected)
    rounding_tol = 0.51 * (10 ** (-decimals))
    # Accept rounded integer/whole-unit statements like 1,500,000 for 1500000.2
    return abs(stated - expected) <= max(rel_tol, rounding_tol)


def _lookup_col(numeric_agg: dict[str, Any], cat_agg: dict[str, Any], raw_col: str) -> tuple[str | None, dict[str, Any] | None]:
    col = raw_col.strip().strip("`\"'")
    if col in numeric_agg:
        return col, numeric_agg[col]
    if col in cat_agg:
        return col, cat_agg[col]
    low = col.lower()
    for name, stats in numeric_agg.items():
        if name.lower() == low:
            return name, stats
    for name, stats in cat_agg.items():
        if name.lower() == low:
            return name, stats
    return None, None


def verify_story_claims(
    story: str,
    safe_payload: dict[str, Any] | None,
    tolerance_pct: float = 0.01,
) -> dict[str, Any]:
    """Compare quantitative claims in markdown against ground-truth aggregate stats."""
    text = str(story or "")
    payload = safe_payload if isinstance(safe_payload, dict) else {}
    numeric_agg = payload.get("numeric_aggregates") or {}
    cat_agg = payload.get("cat_aggregates") or {}
    shape = payload.get("shape") or {}
    anomaly = payload.get("anomaly_summary") or {}
    top_corr = payload.get("top_correlations") or []

    counts: dict[str, int] = {"checked": 0, "matched": 0}
    mismatches: list[dict[str, Any]] = []

    def _record(claim: str, column: str | None, metric: str, stated: float, expected: float, decimals: int) -> None:
        counts["checked"] += 1
        if _within_tolerance(stated, expected, decimals, tolerance_pct):
            counts["matched"] += 1
            return
        rel_err = abs(stated - expected) / max(abs(expected), 1e-9) * 100.0
        mismatches.append({
            "claim": claim[:120],
            "column": column,
            "metric": metric,
            "stated": stated,
            "expected": expected,
            "rel_error_pct": round(rel_err, 2),
        })

    # 1. Inline bracket citations: [col: mean=12.3, n=100, nulls=0]
    #    Support semicolon-separated multi-column brackets: [sales: median=150; units: median=7]
    for m in _INLINE_CITATION_RE.finditer(text):
        full_bracket = m.group(0)
        inner = full_bracket[1:-1]
        segments = [seg.strip() for seg in inner.split(";") if seg.strip()]
        current_col, current_stats = None, None
        for seg in segments:
            if ":" in seg:
                head, rest = seg.split(":", 1)
                resolved_col, resolved_stats = _lookup_col(numeric_agg, cat_agg, head)
                if resolved_col and isinstance(resolved_stats, dict):
                    current_col, current_stats = resolved_col, resolved_stats
                    body = rest
                else:
                    # Ignore non-column metadata labels like "note: ..." without breaking prior column stats.
                    continue
            else:
                body = seg
            if not current_col or not isinstance(current_stats, dict):
                continue
            for kvm in _KV_PAIR_RE.finditer(body):
                metric_key = _METRIC_ALIASES.get(kvm.group(1).lower())
                if not metric_key or metric_key not in current_stats or current_stats[metric_key] is None:
                    continue
                stated, dec = parse_flexible_number(kvm.group(2))
                if stated is None:
                    continue
                _record(full_bracket, current_col, metric_key, stated, float(current_stats[metric_key]), dec)

    # 2. Row count claims (clause-local word-boundary filters so real total-row hallucinations are caught)
    _SUBSET_PREFIX_RE = re.compile(
        r"\b(top|first|last|sample|anomal(?:y|ies|ous)|duplicates?|missing|clusters?|groups?|segments?|"
        r"outliers?|flagged|remaining|other|next|removed|dropped|affected|blank)\b",
        re.IGNORECASE,
    )
    _SUBSET_SUFFIX_RE = re.compile(
        r"^\s+(?:flagged|outliers?|anomal(?:y|ies|ous)|missing|duplicates?|nulls?|empty|blank|"
        r"removed|dropped|omitted|affected|matched|in\s+(?:cluster|group|segment)|have\s+(?:missing|null|blank|outlier|duplicate))",
        re.IGNORECASE,
    )
    _ZERO_EVENT_PREFIX_RE = re.compile(
        r"\b(returned|matched|missing|duplicate|null|flagged|removed|dropped|omitted|outlier|anomal)\w*\b",
        re.IGNORECASE,
    )
    if isinstance(shape.get("rows"), (int, float)) and not isinstance(shape.get("rows"), bool):
        expected_rows = float(shape["rows"])
        for m in _ROWS_CLAIM_RE.finditer(text):
            stated, dec = parse_flexible_number(m.group(1))
            if stated is None:
                continue
            raw_prefix = text[max(0, m.start() - 32):m.start()]
            # Cut lookback at sentence/clause boundary so "0 nulls. Dataset has 999 rows." is still checked.
            clause_prefix = re.split(r"[.!?\n;]", raw_prefix)[-1].lower()
            suffix = text[m.end():min(len(text), m.end() + 36)].lower()
            full_claim = (clause_prefix + " " + m.group(0)).lower()
            if _SUBSET_PREFIX_RE.search(clause_prefix):
                continue
            if _SUBSET_SUFFIX_RE.search(suffix):
                continue
            if stated == 0.0 and expected_rows > 0:
                if _ZERO_EVENT_PREFIX_RE.search(clause_prefix) or "have " in suffix or "missing" in suffix or "null" in suffix:
                    continue
                if "total" not in full_claim and "dataset" not in full_claim and "csv" not in full_claim and "loaded" not in full_claim:
                    continue
            _record(m.group(0), None, "rows", stated, expected_rows, dec)

    # 3. Anomaly count claims
    if isinstance(anomaly.get("anomaly_count"), (int, float)) and not isinstance(anomaly.get("anomaly_count"), bool):
        expected_anom = float(anomaly["anomaly_count"])
        for m in _ANOMALY_CLAIM_RE.finditer(text):
            stated, dec = parse_flexible_number(m.group(1))
            if stated is None:
                continue
            _record(m.group(0), None, "anomaly_count", stated, expected_anom, dec)

    # 4. Pairwise Pearson correlations
    corr_map: dict[tuple[str, str], float] = {}
    for item in top_corr:
        if isinstance(item, dict) and "col1" in item and "col2" in item and item.get("correlation") is not None:
            c1, c2 = str(item["col1"]).lower(), str(item["col2"]).lower()
            corr_map[(c1, c2)] = float(item["correlation"])
            corr_map[(c2, c1)] = float(item["correlation"])
    for m in _CORR_CLAIM_RE.finditer(text):
        pair = (m.group(1).lower(), m.group(2).lower())
        if pair not in corr_map:
            continue
        stated, dec = parse_flexible_number(m.group(3))
        if stated is None:
            continue
        _record(m.group(0), f"{m.group(1)}↔{m.group(2)}", "correlation", stated, corr_map[pair], dec)

    checked = counts["checked"]
    matched = counts["matched"]
    rate = (matched / checked) if checked else None
    return {
        "verified": len(mismatches) == 0,
        "status": "no_claims" if not checked else ("verified" if not mismatches else "mismatch"),
        "checked_count": checked,
        "matched_count": matched,
        "mismatches": mismatches,
        "verification_rate": round(rate, 4) if rate is not None else 0.0,
    }


def build_retry_correction_prompt(original_prompt: str, mismatches: list[dict[str, Any]]) -> str:
    """Append exact ground-truth corrections for a single bounded LLM retry."""
    lines = [
        original_prompt,
        "",
        "CORRECTION REQUIRED — YOUR PREVIOUS DRAFT HAD NUMERIC MISMATCHES:",
    ]
    for item in mismatches[:8]:
        target = f"{item['column']}.{item['metric']}" if item.get("column") else item["metric"]
        lines.append(
            f"- {target}: you wrote {item['stated']}, ground truth is {item['expected']}"
        )
    lines.append("Rewrite the report using ONLY the exact ground-truth numbers above.")
    return "\n".join(lines)


def annotate_unverified_story(story: str, mismatches: list[dict[str, Any]]) -> str:
    """Append a clear human-visible warning when mismatches persist after retry."""
    if not mismatches:
        return story
    details = ", ".join(
        f"{(m['column'] + '.' if m.get('column') else '')}{m['metric']} "
        f"(stated {m['stated']}, expected {m['expected']})"
        for m in mismatches[:4]
    )
    warning = (
        "\n\n> **⚠ Unverified — check Stats tab:** Some numeric claims could not be matched "
        f"within ±1% of deterministic Polars stats: {details}."
    )
    return story.rstrip() + warning
