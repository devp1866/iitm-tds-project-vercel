"""
services/messy_preflight.py — Autolysis v2 (Phase 4)
Bounded detector and reversible 1-click repair engine for messy real-world
spreadsheets and CSVs.

Covers 6 messiness classes:
  1. merged_headers            (openpyxl merged ranges unmerged / forward-filled)
  2. title_rows                (metadata/title rows above true header in top 15 rows)
  3. blank_or_footer_rows      (blank separator rows and Total/Subtotal/Grand Total footers)
  4. currency_columns          ($, ₹, €, £, ¥, AED, USD, INR, EUR, GBP numeric text)
  5. locale_decimal_columns    (European 1.234,56 vs US 1,234.56 decimals)
  6. mixed_date_columns        (DD/MM/YYYY vs MM/DD/YYYY ambiguity + ISO/slash mixing)

All openpyxl loops are explicitly bounded to protect Render 512 MB RAM and CPU.
"""

from __future__ import annotations

import json
import re
from typing import Any

import polars as pl
import structlog

logger = structlog.get_logger()

MAX_SCAN_ROWS = 20
MAX_SCAN_COLS = 100
MAX_HEADER_SEARCH_ROWS = 15
MAX_MERGED_RANGES = 200
MAX_PREFLIGHT_JSON_BYTES = 4_096

DEFAULT_PREFLIGHT_FIXES: dict[str, bool] = {
    "unmerge_headers": True,
    "skip_title_rows": True,
    "drop_blank_and_footer_rows": True,
    "strip_currency_symbols": True,
    "parse_locale_decimals": True,
    "parse_mixed_dates": True,
}

_FIX_KEYS = tuple(DEFAULT_PREFLIGHT_FIXES.keys())

_FOOTER_LABEL_RE = re.compile(
    r"^\s*(?:grand\s+total|sub\s*-?\s*total|totals?|overall\s+total|sum|summary)\b[:\s]*$",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(
    r"^\s*(?:[+\-]\s*)?(?:USD|EUR|GBP|INR|AED|SAR|JPY|CAD|AUD|CHF|[\$€£₹¥])\s*[+\-]?\d[\d.,\s]*$"
    r"|^\s*[+\-]?\d[\d.,\s]*\s*(?:USD|EUR|GBP|INR|AED|SAR|JPY|CAD|AUD|CHF|€|£)\s*$",
    re.IGNORECASE,
)
_CURRENCY_TOKEN_RE = re.compile(r"(?:USD|EUR|GBP|INR|AED|SAR|JPY|CAD|AUD|CHF|[\$€£₹¥])", re.IGNORECASE)
_EU_DECIMAL_RE = re.compile(r"^[+\-]?\d{1,3}(?:\.\d{3})+,\d{1,4}$|^[+\-]?\d+,\d{1,4}$")
_US_DECIMAL_RE = re.compile(r"^[+\-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$|^[+\-]?\d+\.\d+$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?$")
_SLASH_DATE_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
_DASH_DMY_RE = re.compile(r"^(\d{1,2})-(\d{1,2})-(\d{4})$")
_INDIAN_FY_RE = re.compile(r"^\s*FY\s*['’]?\d{2,4}\s*[-/]\s*\d{2,4}\s*$", re.IGNORECASE)
_HIJRI_YEAR_RE = re.compile(
    r"^\s*1[345]\d{2}\s*(?:AH|H|هـ|ه)\s*$|(?:محرم|صفر|ربيع|جمادى|رجب|شعبان|رمضان|شوال|ذو\s+القعدة|ذو\s+الحجة)",
    re.IGNORECASE,
)


def parse_preflight_fixes(raw: Any) -> dict[str, bool]:
    """Validate and normalize optional preflight_fixes JSON string or dict."""
    if raw is None or raw == "":
        return dict(DEFAULT_PREFLIGHT_FIXES)
    if isinstance(raw, str):
        if len(raw) > MAX_PREFLIGHT_JSON_BYTES:
            raise ValueError("preflight_fixes JSON is too large.")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid preflight_fixes JSON: {exc.msg}") from exc
    elif isinstance(raw, dict):
        data = raw
    else:
        raise ValueError("preflight_fixes must be a JSON object.")

    if not isinstance(data, dict):
        raise ValueError("preflight_fixes must be a JSON object.")

    fixes = dict(DEFAULT_PREFLIGHT_FIXES)
    for key in _FIX_KEYS:
        if key in data:
            val = data[key]
            if not isinstance(val, bool):
                raise ValueError(f"preflight_fixes.{key} must be a boolean.")
            fixes[key] = val
    return fixes


def _is_empty_cell(val: Any) -> bool:
    return val is None or (isinstance(val, str) and val.strip() == "")


def _is_number_like(val: Any) -> bool:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return True
    if isinstance(val, str):
        s = val.strip().replace(",", "")
        if not s:
            return False
        try:
            float(s)
            return True
        except ValueError:
            return False
    return False


def _is_footer_row(row: list[Any] | tuple[Any, ...]) -> bool:
    """Return True if a row looks like a Total/Subtotal/Grand Total summary row."""
    non_empty = [c for c in row if not _is_empty_cell(c)]
    if not non_empty:
        return False
    # Check first two non-empty cells for footer keyword labels
    for cell in row[:3]:
        if isinstance(cell, str) and _FOOTER_LABEL_RE.match(cell.strip()):
            return True
    return False


def _detect_header_row_index(rows: list[list[Any]]) -> int:
    """Pick the most likely header row inside the first MAX_HEADER_SEARCH_ROWS rows."""
    if not rows:
        return 0
    limit = min(len(rows), MAX_HEADER_SEARCH_ROWS)
    best_idx = 0
    best_score = -1.0

    for idx in range(limit):
        row = rows[idx]
        non_empty = [c for c in row if not _is_empty_cell(c)]
        if not non_empty:
            continue
        str_cells = [c for c in non_empty if isinstance(c, str) and not _is_number_like(c)]
        unique_ratio = len({str(c).strip().lower() for c in non_empty}) / len(non_empty)
        str_ratio = len(str_cells) / len(non_empty)
        # Penalize single-cell banner/title rows heavily
        if len(non_empty) == 1 and limit > 1:
            width_bonus = 0.0
        else:
            width_bonus = min(len(non_empty), 12) * 1.2
        score = width_bonus + (str_ratio * 6.0) + (unique_ratio * 3.0)
        # Slightly prefer earlier rows on ties so normal row-0 headers stay row 0
        if idx == 0:
            score += 0.5
        # Verify the row immediately below has data density
        if idx + 1 < len(rows):
            below = [c for c in rows[idx + 1] if not _is_empty_cell(c)]
            if len(below) >= max(2, int(len(non_empty) * 0.5)):
                score += 2.0
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _parse_currency_value(text: str) -> tuple[float | None, str | None]:
    """Strip currency symbol/code and parse numeric value (supports US and EU decimals)."""
    s = text.strip()
    if not s or not _CURRENCY_RE.match(s):
        return None, None
    tok_match = _CURRENCY_TOKEN_RE.search(s)
    currency = tok_match.group(0).upper() if tok_match else None
    cleaned = _CURRENCY_TOKEN_RE.sub("", s).replace(" ", "").strip()
    val = _parse_locale_float(cleaned)
    return val, currency


def _parse_locale_float(text: str) -> float | None:
    """Parse US (1,234.56), European (1.234,56), or plain numeric string into float."""
    s = text.strip().replace("\u00a0", "").replace(" ", "")
    if not s:
        return None
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            # European: 1.234,56
            s = s.replace(".", "").replace(",", ".")
        else:
            # US/UK/IN: 1,234.56 or 1,23,456.78
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and 1 <= len(parts[1]) <= 2 and parts[0].lstrip("+-").isdigit():
            s = s.replace(",", ".")
        elif all(len(p) == 3 for p in parts[1:]):
            s = s.replace(",", "")
        elif (
            len(parts) >= 3
            and len(parts[-1]) == 3
            and all(p.isdigit() and len(p) in (2, 3) for p in parts[1:-1])
            and parts[0].lstrip("+-").isdigit()
        ):
            # Indian numbering format: 1,25,000 or 12,50,00,000
            s = s.replace(",", "")
        else:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def _analyze_date_column(values: list[str]) -> dict[str, Any] | None:
    """Detect ISO/slash/dash date mixtures and DD/MM vs MM/DD ambiguity."""
    iso_n = 0
    dmy_certain = 0
    mdy_certain = 0
    ambiguous = 0
    for raw in values[:200]:
        s = raw.strip()
        if not s:
            continue
        if _ISO_DATE_RE.match(s):
            iso_n += 1
            continue
        m = _SLASH_DATE_RE.match(s) or _DASH_DMY_RE.match(s)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if a > 12 and 1 <= b <= 12:
                dmy_certain += 1
            elif b > 12 and 1 <= a <= 12:
                mdy_certain += 1
            elif 1 <= a <= 12 and 1 <= b <= 12:
                ambiguous += 1
    slash_total = dmy_certain + mdy_certain + ambiguous
    if slash_total == 0:
        return None
    if iso_n > 0 or (dmy_certain > 0 and mdy_certain > 0) or ambiguous > 0:
        inferred = "DMY" if dmy_certain > mdy_certain else ("MDY" if mdy_certain > dmy_certain else "AMBIGUOUS")
        return {
            "iso_count": iso_n,
            "dmy_certain": dmy_certain,
            "mdy_certain": mdy_certain,
            "ambiguous": ambiguous,
            "inferred": inferred,
        }
    return None


def _normalize_headers(raw_names: list[Any]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for idx, val in enumerate(raw_names):
        clean = str(val if val is not None else "").lstrip("\ufeff").strip()
        if not clean:
            clean = f"column_{idx + 1}"
        count = seen.get(clean, 0) + 1
        seen[clean] = count
        out.append(clean if count == 1 else f"{clean}_{count}")
    return out


def _inspect_column_values(col_name: str, values: list[Any]) -> dict[str, Any]:
    """Classify a single column's string values for currency, locale decimals, and mixed dates."""
    str_vals = [str(v).strip() for v in values[:200] if not _is_empty_cell(v) and isinstance(v, str)]
    if not str_vals:
        return {}
    n = len(str_vals)
    findings: dict[str, Any] = {}

    curr_hits = [(_parse_currency_value(s)) for s in str_vals]
    curr_ok = [(v, c) for v, c in curr_hits if v is not None]
    if len(curr_ok) >= max(2, int(n * 0.6)):
        currencies = sorted({c for _, c in curr_ok if c})
        findings["currency"] = currencies or ["CUR"]

    eu_hits = sum(1 for s in str_vals if _EU_DECIMAL_RE.match(s))
    us_hits = sum(1 for s in str_vals if _US_DECIMAL_RE.match(s))
    if eu_hits >= max(2, int(n * 0.5)) and eu_hits >= us_hits:
        findings["locale_decimal"] = {"eu_count": eu_hits, "us_count": us_hits}

    date_info = _analyze_date_column(str_vals)
    if date_info:
        findings["mixed_dates"] = date_info
    return findings


def _build_issues_from_columns(col_names: list[str], data_rows: list[list[Any]]) -> list[dict[str, Any]]:
    curr_cols: dict[str, list[str]] = {}
    eu_cols: list[str] = []
    date_cols: dict[str, dict[str, Any]] = {}

    for ci, name in enumerate(col_names):
        col_vals = [r[ci] if ci < len(r) else None for r in data_rows]
        f = _inspect_column_values(name, col_vals)
        if "currency" in f:
            curr_cols[name] = f["currency"]
        if "locale_decimal" in f:
            eu_cols.append(name)
        if "mixed_dates" in f:
            date_cols[name] = f["mixed_dates"]

    issues: list[dict[str, Any]] = []
    if curr_cols:
        all_curr = sorted({sym for syms in curr_cols.values() for sym in syms})
        issues.append({
            "id": "currency_columns",
            "kind": "currency_columns",
            "severity": "warn",
            "label": f"Currency strings detected ({', '.join(all_curr[:4])})",
            "detail": f"Strip currency symbols in {', '.join(list(curr_cols.keys())[:4])} while keeping currency metadata.",
            "columns": list(curr_cols.keys()),
            "fix_key": "strip_currency_symbols",
            "recommended": True,
            "meta": {"currencies": curr_cols},
        })
    if eu_cols:
        issues.append({
            "id": "locale_decimal_columns",
            "kind": "locale_decimal_columns",
            "severity": "warn",
            "label": "Locale decimals (1.234,56) detected",
            "detail": f"Convert European/Latin comma-decimal numbers in {', '.join(eu_cols[:4])}.",
            "columns": eu_cols,
            "fix_key": "parse_locale_decimals",
            "recommended": True,
            "meta": {},
        })
    if date_cols:
        amb_cols = [c for c, info in date_cols.items() if info["inferred"] == "AMBIGUOUS"]
        issues.append({
            "id": "mixed_date_columns",
            "kind": "mixed_date_columns",
            "severity": "warn" if amb_cols else "info",
            "label": "Mixed or ambiguous date formats",
            "detail": (
                f"Detected mixed/ambiguous dates in {', '.join(list(date_cols.keys())[:4])}."
                + (f" DD/MM vs MM/DD ambiguous in: {', '.join(amb_cols[:3])}." if amb_cols else "")
            ),
            "columns": list(date_cols.keys()),
            "fix_key": "parse_mixed_dates",
            "recommended": True,
            "meta": {"dates": date_cols},
        })
    issues.extend(detect_regional_date_conventions(col_names, data_rows))
    return issues


def detect_regional_date_conventions(
    col_names: list[str],
    data_rows: list[list[Any]],
) -> list[dict[str, Any]]:
    """Annotate Indian Apr–Mar fiscal years (FY2025-26) & Hijri dates without mutating data."""
    fy_cols: list[str] = []
    hijri_cols: list[str] = []
    for ci, name in enumerate(col_names):
        samples = [
            str(r[ci]).strip()
            for r in data_rows[:100]
            if ci < len(r) and not _is_empty_cell(r[ci])
        ]
        if not samples:
            continue
        fy_hits = sum(1 for s in samples if _INDIAN_FY_RE.match(s))
        hijri_hits = sum(1 for s in samples if _HIJRI_YEAR_RE.search(s))
        if fy_hits >= max(2, int(len(samples) * 0.5)):
            fy_cols.append(name)
        if hijri_hits >= max(2, int(len(samples) * 0.5)):
            hijri_cols.append(name)

    notes: list[dict[str, Any]] = []
    if fy_cols:
        notes.append({
            "id": "indian_fiscal_year",
            "kind": "regional_date_note",
            "severity": "info",
            "label": "Indian fiscal-year labels detected (Apr–Mar)",
            "detail": f"Preserving labels verbatim in {', '.join(fy_cols[:4])} (no automatic date conversion applied).",
            "columns": fy_cols,
            "fix_key": None,
            "recommended": False,
            "meta": {"convention": "indian_fy_apr_mar"},
        })
    if hijri_cols:
        notes.append({
            "id": "hijri_calendar_note",
            "kind": "regional_date_note",
            "severity": "info",
            "label": "Hijri calendar markers detected",
            "detail": f"Preserving Hijri values verbatim in {', '.join(hijri_cols[:4])} (no Gregorian conversion applied).",
            "columns": hijri_cols,
            "fix_key": None,
            "recommended": False,
            "meta": {"convention": "hijri"},
        })
    return notes


def detect_csv_title_row(
    file_path: str,
    encoding: str = "utf-8",
    separator: str = ",",
    max_lines: int = MAX_HEADER_SEARCH_ROWS,
) -> int:
    """Detect the 0-based physical line index of the true header row in a CSV/TSV.

    Reads a bounded 64 KB prefix and preserves blank-line counts so callers can pass
    the returned offset directly to ``polars.read_csv(..., skip_rows=...)``.
    """
    import csv

    try:
        with open(file_path, "rb") as handle:
            raw = handle.read(65_536)
        text = raw.decode(encoding if encoding != "utf8-lossy" else "utf-8", errors="replace")
    except OSError:
        return 0

    raw_lines = text.splitlines()
    if len(raw_lines) < 2:
        return 0

    # Map non-blank scanned rows back to their physical line index for skip_rows.
    non_empty_rows: list[list[str]] = []
    phys_indices: list[int] = []
    for phys_idx, line in enumerate(raw_lines):
        if not line.strip():
            continue
        try:
            parsed = next(csv.reader([line], delimiter=separator))
        except Exception:
            parsed = line.split(separator)
        non_empty_rows.append(parsed)
        phys_indices.append(phys_idx)
        if len(non_empty_rows) >= max(2, min(max_lines, MAX_HEADER_SEARCH_ROWS)):
            break

    if len(non_empty_rows) < 2:
        return 0

    best_rel = _detect_header_row_index(non_empty_rows)
    if best_rel <= 0:
        return 0
    return phys_indices[best_rel]


def detect_xlsx_messiness(
    file_path: str,
    sheet_name: str | None = None,
    max_scan_rows: int = MAX_SCAN_ROWS,
    max_scan_cols: int = MAX_SCAN_COLS,
) -> dict[str, Any]:
    """Scan an XLSX worksheet with bounded loops to detect all 6 messiness classes."""
    import openpyxl

    from services.analysis import _validate_xlsx_archive

    _validate_xlsx_archive(file_path)
    wb = openpyxl.load_workbook(file_path, read_only=False, data_only=True)
    try:
        sheets = list(wb.sheetnames)
        if not sheets:
            return {"has_issues": False, "recommended_header_row": 0, "issues": []}
        active = sheet_name if sheet_name in sheets else sheets[0]
        ws = wb[active]

        # 1. Merged headers (bounded range inspection prevents workbook DoS)
        merged_header_ranges = []
        for idx, rng in enumerate(ws.merged_cells.ranges):
            if idx >= MAX_MERGED_RANGES:
                break
            if rng.min_row <= 5 and rng.min_col <= max_scan_cols:
                merged_header_ranges.append({
                    "min_row": rng.min_row,
                    "max_row": rng.max_row,
                    "min_col": rng.min_col,
                    "max_col": rng.max_col,
                })

        scan_limit = min(max(ws.max_row or 0, 0), max(max_scan_rows, 50))
        raw_rows = [
            list(r)
            for r in ws.iter_rows(
                min_row=1,
                max_row=max(1, scan_limit),
                max_col=min(max(ws.max_column or 1, 1), max_scan_cols),
                values_only=True,
            )
        ]
    finally:
        wb.close()

    issues: list[dict[str, Any]] = []
    header_idx = _detect_header_row_index(raw_rows)

    if merged_header_ranges:
        issues.append({
            "id": "merged_headers",
            "kind": "merged_headers",
            "severity": "warn",
            "label": f"Merged header cells ({len(merged_header_ranges)})",
            "detail": "Unmerge top header ranges and forward-fill group labels as Group__Metric.",
            "columns": [],
            "fix_key": "unmerge_headers",
            "recommended": True,
            "meta": {"ranges_count": len(merged_header_ranges)},
        })

    if header_idx > 0:
        issues.append({
            "id": "title_rows",
            "kind": "title_rows",
            "severity": "warn",
            "label": f"Title/metadata rows detected (skip top {header_idx})",
            "detail": f"True column header appears on row {header_idx + 1}.",
            "columns": [],
            "fix_key": "skip_title_rows",
            "recommended": True,
            "meta": {"header_row_idx": header_idx},
        })

    data_rows = raw_rows[header_idx + 1:] if header_idx < len(raw_rows) else []
    blank_count = sum(1 for r in data_rows if all(_is_empty_cell(v) for v in r))
    footer_count = sum(1 for r in data_rows if _is_footer_row(r))
    if blank_count > 0 or footer_count > 0:
        parts = []
        if blank_count:
            parts.append(f"{blank_count} blank separator row(s)")
        if footer_count:
            parts.append(f"{footer_count} footer total row(s)")
        issues.append({
            "id": "blank_or_footer_rows",
            "kind": "blank_or_footer_rows",
            "severity": "warn" if footer_count else "info",
            "label": "Blank or footer total rows detected",
            "detail": f"Remove {' and '.join(parts)} before computing statistics.",
            "columns": [],
            "fix_key": "drop_blank_and_footer_rows",
            "recommended": True,
            "meta": {"blank_rows": blank_count, "footer_rows": footer_count},
        })

    header_raw = raw_rows[header_idx] if header_idx < len(raw_rows) else []
    col_names = _normalize_headers(header_raw)
    non_empty_data = [r for r in data_rows if any(not _is_empty_cell(v) for v in r) and not _is_footer_row(r)]
    issues.extend(_build_issues_from_columns(col_names, non_empty_data))

    return {
        "has_issues": len(issues) > 0,
        "recommended_header_row": header_idx,
        "issues": issues,
    }


def detect_frame_messiness(df: pl.DataFrame) -> dict[str, Any]:
    """Detect footer totals, currency strings, locale decimals, and mixed dates on a Polars DataFrame."""
    if df.height == 0 or df.width == 0:
        return {"has_issues": False, "recommended_header_row": 0, "issues": []}
    rows = [list(r) for r in df.head(200).iter_rows()]
    issues: list[dict[str, Any]] = []
    footer_count = sum(1 for r in rows if _is_footer_row(r))
    if footer_count:
        issues.append({
            "id": "blank_or_footer_rows",
            "kind": "blank_or_footer_rows",
            "severity": "warn",
            "label": "Footer total rows detected",
            "detail": f"Remove {footer_count} Total/Subtotal row(s) before computing statistics.",
            "columns": [],
            "fix_key": "drop_blank_and_footer_rows",
            "recommended": True,
            "meta": {"blank_rows": 0, "footer_rows": footer_count},
        })
    non_footer = [r for r in rows if not _is_footer_row(r)]
    issues.extend(_build_issues_from_columns(list(df.columns), non_footer))
    return {"has_issues": len(issues) > 0, "recommended_header_row": 0, "issues": issues}


def _convert_date_series(vals: list[str], inferred: str) -> tuple[list[str | None], bool]:
    """Convert ISO / unambiguous slash-dash dates to ISO YYYY-MM-DD strings.

    Ambiguous DD/MM vs MM/DD columns are NOT silently mutated; flag ambiguous=True.
    """
    from datetime import date

    if inferred == "AMBIGUOUS":
        return [v if _is_empty_cell(v) else v.strip() for v in vals], True

    out: list[str | None] = []
    for raw in vals:
        if _is_empty_cell(raw):
            out.append(None)
            continue
        s = str(raw).strip()
        if _ISO_DATE_RE.match(s):
            out.append(s[:10])
            continue
        m = _SLASH_DATE_RE.match(s) or _DASH_DMY_RE.match(s)
        if m:
            a, b, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
            day, month = (a, b) if inferred == "DMY" else (b, a)
            try:
                out.append(date(yr, month, day).isoformat())
                continue
            except ValueError:
                out.append(None)
                continue
        out.append(None)
    return out, False


def apply_frame_preflight_fixes(
    df: pl.DataFrame,
    fixes: dict[str, bool] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Apply safe preflight repairs (footer rows, currencies, locale decimals, dates) to a DataFrame."""
    cfg = parse_preflight_fixes(fixes)
    report: dict[str, Any] = {
        "applied": [],
        "currency_metadata": {},
        "ambiguous_date_columns": [],
        "footer_rows_removed": 0,
    }
    if df.height == 0 or df.width == 0:
        return df, report

    out = df
    if cfg["drop_blank_and_footer_rows"]:
        first_cols = out.columns[:3]
        keep_mask = []
        for row in out.iter_rows():
            if all(_is_empty_cell(v) for v in row) or _is_footer_row(row[:len(first_cols)]):
                keep_mask.append(False)
            else:
                keep_mask.append(True)
        removed = keep_mask.count(False)
        if removed:
            out = out.filter(pl.Series(keep_mask))
            report["footer_rows_removed"] = removed
            report["applied"].append(f"Removed {removed} blank/footer total row(s).")

    str_cols = [c for c in out.columns if out[c].dtype in (pl.Utf8, pl.String)]
    for col in str_cols:
        sample = [v for v in out[col].head(200).to_list() if isinstance(v, str) and v.strip()]
        if not sample:
            continue
        findings = _inspect_column_values(col, sample)

        if cfg["strip_currency_symbols"] and "currency" in findings:
            parsed_vals = []
            currencies: set[str] = set()
            for raw in out[col].to_list():
                if _is_empty_cell(raw):
                    parsed_vals.append(None)
                    continue
                val, curr = _parse_currency_value(str(raw))
                if val is not None:
                    parsed_vals.append(val)
                    if curr:
                        currencies.add(curr)
                else:
                    parsed_vals.append(_parse_locale_float(str(raw)))
            out = out.with_columns(pl.Series(col, parsed_vals, dtype=pl.Float64))
            report["currency_metadata"][col] = sorted(currencies)
            report["applied"].append(f"Stripped currency symbols in '{col}' ({', '.join(sorted(currencies))}).")
            continue

        if cfg["parse_locale_decimals"] and "locale_decimal" in findings:
            parsed_vals = [
                None if _is_empty_cell(raw) else _parse_locale_float(str(raw))
                for raw in out[col].to_list()
            ]
            out = out.with_columns(pl.Series(col, parsed_vals, dtype=pl.Float64))
            report["applied"].append(f"Converted locale decimals (1.234,56) in '{col}'.")
            continue

        if cfg["parse_mixed_dates"] and "mixed_dates" in findings:
            info = findings["mixed_dates"]
            converted, is_ambiguous = _convert_date_series(out[col].to_list(), info["inferred"])
            if is_ambiguous:
                report["ambiguous_date_columns"].append(col)
                report["applied"].append(
                    f"Flagged ambiguous DD/MM vs MM/DD dates in '{col}' (left unchanged to avoid silent mis-parsing)."
                )
            else:
                out = out.with_columns(pl.Series(col, converted, dtype=pl.Utf8).str.to_date(strict=False).alias(col))
                report["applied"].append(f"Normalized mixed dates in '{col}' using {info['inferred']} order.")

    return out, report


def apply_xlsx_preflight_fixes(
    file_path: str,
    sheet_name: str | None = None,
    fixes: dict[str, bool] | None = None,
    max_rows: int = 100_000,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load an XLSX worksheet, unmerge top headers, skip title rows, and apply preflight fixes."""
    import openpyxl

    from services.analysis import _validate_xlsx_archive

    _validate_xlsx_archive(file_path)
    cfg = parse_preflight_fixes(fixes)
    wb = openpyxl.load_workbook(file_path, read_only=False, data_only=True)
    report: dict[str, Any] = {
        "applied": [],
        "currency_metadata": {},
        "ambiguous_date_columns": [],
        "footer_rows_removed": 0,
        "header_row_used": 0,
        "merged_ranges_unmerged": 0,
    }
    try:
        sheets = list(wb.sheetnames)
        if not sheets:
            raise ValueError("Workbook contains no sheets.")
        active = sheet_name if sheet_name in sheets else sheets[0]
        ws = wb[active]

        if cfg["unmerge_headers"]:
            header_ranges = []
            for idx, rng in enumerate(list(ws.merged_cells.ranges)):
                if idx >= MAX_MERGED_RANGES:
                    break
                if rng.min_row <= 5:
                    header_ranges.append(rng)
            for rng in header_ranges:
                val = ws.cell(row=rng.min_row, column=rng.min_col).value
                ws.unmerge_cells(str(rng))
                for r in range(rng.min_row, min(rng.max_row, 5) + 1):
                    for c in range(rng.min_col, min(rng.max_col, MAX_SCAN_COLS) + 1):
                        ws.cell(row=r, column=c, value=val)
                report["merged_ranges_unmerged"] += 1
            if report["merged_ranges_unmerged"]:
                report["applied"].append(
                    f"Unmerged and forward-filled {report['merged_ranges_unmerged']} header range(s)."
                )

        max_r = min(ws.max_row or 0, max_rows + MAX_HEADER_SEARCH_ROWS + 5)
        max_c = min(ws.max_column or 0, 200)
        grid = [
            list(r)
            for r in ws.iter_rows(min_row=1, max_row=max(1, max_r), max_col=max(1, max_c), values_only=True)
        ]
    finally:
        wb.close()

    if not grid:
        raise ValueError("XLSX worksheet is empty.")

    header_idx = _detect_header_row_index(grid) if cfg["skip_title_rows"] else 0
    # When top row was merged into group spans above a subheader row, advance header_idx to the subheader
    if (
        cfg["unmerge_headers"]
        and report["merged_ranges_unmerged"] > 0
        and header_idx == 0
        and len(grid) > 2
    ):
        row0 = [c for c in grid[0] if not _is_empty_cell(c)]
        row1 = [c for c in grid[1] if not _is_empty_cell(c)]
        if (
            row0
            and row1
            and len({str(c).strip().lower() for c in row0}) < len(row0)
            and all(isinstance(c, str) and not _is_number_like(c) for c in row1)
        ):
            header_idx = 1
    report["header_row_used"] = header_idx
    if header_idx > 0:
        report["applied"].append(f"Skipped {header_idx} title/metadata row(s) above header.")

    # Combine 2-row merged group header + subheader into Group__Metric when detected
    if (
        cfg["unmerge_headers"]
        and report["merged_ranges_unmerged"] > 0
        and header_idx > 0
        and header_idx < len(grid)
    ):
        parent = grid[header_idx - 1]
        child = grid[header_idx]
        if any(not _is_empty_cell(x) for x in parent) and len(child) >= 2:
            combined = []
            for ci in range(max(len(parent), len(child))):
                p = str(parent[ci]).strip() if ci < len(parent) and not _is_empty_cell(parent[ci]) else ""
                ch = str(child[ci]).strip() if ci < len(child) and not _is_empty_cell(child[ci]) else ""
                if p and ch and p.lower() != ch.lower():
                    combined.append(f"{p}__{ch}")
                else:
                    combined.append(ch or p)
            header_raw = combined
        else:
            header_raw = grid[header_idx]
    else:
        header_raw = grid[header_idx]

    # Trim trailing fully empty header columns
    data_rows = grid[header_idx + 1:]
    width = len(header_raw)
    while width > 0 and _is_empty_cell(header_raw[width - 1]) and all(
        (len(r) < width or _is_empty_cell(r[width - 1])) for r in data_rows[:100]
    ):
        width -= 1
    col_names = _normalize_headers(header_raw[:width])

    if not col_names:
        raise ValueError("XLSX worksheet contains no usable column headers.")

    # Build column-oriented dict as safe strings/values so Polars doesn't choke on mixed cell types
    columns_data: dict[str, list[Any]] = {c: [] for c in col_names}
    for row in data_rows[:max_rows]:
        padded = list(row[:width]) + [None] * max(0, width - len(row))
        if cfg["drop_blank_and_footer_rows"] and (all(_is_empty_cell(v) for v in padded) or _is_footer_row(padded)):
            report["footer_rows_removed"] += 1
            continue
        for c, v in zip(col_names, padded):
            if v is None or isinstance(v, (bool, int, float, str)):
                columns_data[c].append(v)
            elif hasattr(v, "isoformat"):
                columns_data[c].append(v.isoformat())
            else:
                columns_data[c].append(str(v))

    if report["footer_rows_removed"]:
        report["applied"].append(f"Removed {report['footer_rows_removed']} blank/footer total row(s).")

    # Infer consistent Polars column types cleanly (avoiding mixed int/str schema errors)
    series_list = []
    for c, vals in columns_data.items():
        non_null = [v for v in vals if v is not None]
        if not non_null:
            series_list.append(pl.Series(c, vals, dtype=pl.Utf8))
        elif all(isinstance(v, bool) for v in non_null):
            series_list.append(pl.Series(c, vals, dtype=pl.Boolean))
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
            series_list.append(pl.Series(c, [float(v) if v is not None else None for v in vals], dtype=pl.Float64))
        else:
            series_list.append(pl.Series(c, [None if v is None else str(v) for v in vals], dtype=pl.Utf8))

    df = pl.DataFrame(series_list)
    df, frame_report = apply_frame_preflight_fixes(df, cfg)
    report["applied"].extend(frame_report["applied"])
    report["currency_metadata"].update(frame_report["currency_metadata"])
    report["ambiguous_date_columns"].extend(frame_report["ambiguous_date_columns"])
    report["footer_rows_removed"] += frame_report["footer_rows_removed"]
    return df, report
