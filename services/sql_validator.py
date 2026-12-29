"""
services/sql_validator.py — Autolysis v2 (Phase 3)
Strict read-only DuckDB SQL allowlist validator.

Blocks multi-statement queries, comment smuggling, DDL/DML, file/network
functions, external replacement scans (FROM 'http://...' / '/etc/passwd'),
and administrative commands before generated SQL is returned to the browser.
"""

from __future__ import annotations

import re

MAX_SQL_LENGTH = 4_000

_FORBIDDEN_KEYWORDS = frozenset({
    "insert", "update", "delete", "drop", "alter", "create", "truncate",
    "replace", "merge", "copy", "export", "import", "attach", "detach",
    "install", "load", "pragma", "set", "reset", "call", "execute",
    "prepare", "deallocate", "vacuum", "checkpoint", "use", "show",
    "describe", "summarize", "grant", "revoke", "begin", "commit",
    "rollback", "savepoint", "listen", "notify", "transaction", "httpfs",
    "force", "secret", "secrets", "extension", "extensions",
})

_FORBIDDEN_FUNCTIONS = frozenset({
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
    "read_json_objects", "read_ndjson", "read_ndjson_auto", "read_ndjson_objects",
    "read_xlsx", "read_blob", "read_text",
    "glob", "http_get", "http_post", "getenv", "current_setting",
    "duckdb_settings", "duckdb_secrets", "duckdb_databases", "duckdb_extensions",
    "duckdb_memory", "duckdb_tables", "duckdb_columns", "duckdb_functions",
    "pragma_database_list", "pragma_version", "pragma_platform", "pragma_storage_info",
    "sqlite_scan", "postgres_scan", "mysql_scan", "iceberg_scan", "delta_scan",
    "csv_scan", "json_scan", "ndjson_scan", "excel_scan",
    "sniff_csv", "parquet_scan", "parquet_metadata", "parquet_schema",
    "st_read", "excel_text", "system", "shell", "popen",
    "dblink", "query_to_xml", "database_to_xml", "schema_to_xml",
    "table_to_xml", "cursor_to_xml", "set_config", "txid_current",
    "pg_sleep", "pg_read_file", "pg_ls_dir", "pg_stat_file",
    "lo_import", "lo_export",
})
_METRIC_FORBIDDEN_KEYWORDS = _FORBIDDEN_KEYWORDS | frozenset({
    "select", "with", "from", "join", "union", "intersect", "except",
    "into", "lateral", "values", "table",
})
_METRIC_CLAUSE_KEYWORDS = frozenset({
    "case", "when", "then", "else", "end", "and", "or", "not", "is",
    "null", "true", "false", "as", "distinct", "filter", "where",
    "over", "partition", "by", "order", "asc", "desc", "in", "like",
    "ilike", "between", "cast", "nulls", "first", "last", "rows",
    "range", "groups", "unbounded", "preceding", "following", "current",
    "row", "interval",
})
_FORBIDDEN_FUNC_PREFIXES = ("pragma_", "duckdb_", "pg_", "lo_")
_FROM_CLAUSE_END_WORDS = frozenset({
    "where", "group", "having", "order", "limit", "offset", "union",
    "intersect", "except", "qualify", "window", "select",
})

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_URI_SCHEME_RE = re.compile(
    r"^(?:https?|ftp|file|s3a?|gs|hf|az|abfss?|r2|oci)://",
    re.IGNORECASE,
)


def _strip_single_trailing_semicolon(sql: str) -> str:
    s = sql.strip()
    if s.endswith(";"):
        s = s[:-1].strip()
    return s


def _tokenize_outside_quotes(sql: str) -> list[tuple[str, str]]:
    """Scan SQL returning ``(kind, value)`` tokens while rejecting comments and extra ``;``.

    Kinds emitted: ``"word"``, ``"string"``, ``"ident"``, ``"punct"``.
    Raises ``ValueError`` on unclosed quotes, embedded semicolons, or SQL comments.
    """
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "\x00":
            raise ValueError("SQL must not contain null bytes.")
        # Reject line/block comments outside quoted literals/identifiers
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            raise ValueError("SQL comments ('--') are not allowed.")
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            raise ValueError("SQL block comments ('/* */') are not allowed.")
        if ch == ";":
            raise ValueError("Only a single read-only SQL statement is allowed.")
        if ch == "$":
            raise ValueError("Dollar-quoted strings ('$$') are not allowed.")
        if ch in {"E", "e"} and i + 1 < n and sql[i + 1] == "'":
            raise ValueError("Escape string literals (E'...') are not allowed.")
        if ch == "'":
            j = i + 1
            buf: list[str] = []
            closed = False
            while j < n:
                if sql[j] == "'":
                    if j + 1 < n and sql[j + 1] == "'":
                        buf.append("'")
                        j += 2
                        continue
                    closed = True
                    j += 1
                    break
                buf.append(sql[j])
                j += 1
            if not closed:
                raise ValueError("Unterminated string literal in SQL.")
            tokens.append(("string", "".join(buf)))
            i = j
            continue
        if ch == '"':
            j = i + 1
            buf = []
            closed = False
            while j < n:
                if sql[j] == '"':
                    if j + 1 < n and sql[j + 1] == '"':
                        buf.append('"')
                        j += 2
                        continue
                    closed = True
                    j += 1
                    break
                buf.append(sql[j])
                j += 1
            if not closed:
                raise ValueError("Unterminated quoted identifier in SQL.")
            tokens.append(("ident", "".join(buf)))
            i = j
            continue
        m = _WORD_RE.match(sql, i)
        if m:
            tokens.append(("word", m.group(0)))
            i = m.end()
            continue
        tokens.append(("punct", ch))
        i += 1
    return tokens


def validate_readonly_sql(raw_sql: str, max_length: int = MAX_SQL_LENGTH) -> str:
    """Validate that ``raw_sql`` is a single safe read-only DuckDB SELECT/WITH query.

    Returns the normalized SQL string (without trailing semicolon) or raises
    ``ValueError`` with a clear user-safe explanation.
    """
    if not isinstance(raw_sql, str):
        raise ValueError("SQL query must be a string.")
    if len(raw_sql) > max_length:
        raise ValueError(f"SQL query exceeds maximum length ({max_length} chars).")

    # Strip optional markdown code fences returned by LLMs
    cleaned = raw_sql.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    cleaned = _strip_single_trailing_semicolon(cleaned)
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")

    tokens = _tokenize_outside_quotes(cleaned)
    if not tokens:
        raise ValueError("SQL query cannot be empty.")

    first_kind, first_val = tokens[0]
    if first_kind != "word" or first_val.lower() not in {"select", "with"}:
        raise ValueError("Only read-only SELECT or WITH queries are allowed.")

    in_from_clause = False
    for idx, (kind, val) in enumerate(tokens):
        if kind == "word":
            low = val.lower()
            if low in _FORBIDDEN_KEYWORDS:
                raise ValueError(f"Forbidden SQL keyword detected: {val.upper()}.")
            if low in _FORBIDDEN_FUNCTIONS or low.startswith(_FORBIDDEN_FUNC_PREFIXES):
                # Block regardless of spacing before '(' to prevent bypasses
                raise ValueError(f"Forbidden SQL function or table reader: {val}.")
            if low in {"from", "join"}:
                in_from_clause = True
            elif low in _FROM_CLAUSE_END_WORDS:
                in_from_clause = False
        elif kind == "ident":
            low = val.lower()
            if low in _FORBIDDEN_FUNCTIONS or low.startswith(_FORBIDDEN_FUNC_PREFIXES):
                raise ValueError(f"Forbidden SQL function or table reader: {val}.")
        elif kind == "string":
            # Block DuckDB file/URL replacement scans including comma joins: FROM t, 'foo.csv'
            if in_from_clause:
                raise ValueError("Reading external files or URLs in FROM/JOIN is not allowed.")
            if _URI_SCHEME_RE.match(val.strip()) and idx > 0 and tokens[idx - 1] == ("punct", "("):
                raise ValueError("External URLs inside SQL function calls are not allowed.")
        elif kind == "punct" and val == ")":
            if in_from_clause and idx + 1 < len(tokens) and tokens[idx + 1] == ("word", "as"):
                pass

    return cleaned


def validate_metric_expression(raw_expr: str, max_length: int = 240) -> str:
    """Validate a pure scalar/aggregate KPI expression (no DDL/DML/subqueries/comments).

    Reuses ``_tokenize_outside_quotes`` so comments, semicolons, dollar quotes,
    escape strings, and null bytes are rejected consistently with DuckDB SQL chat.
    """
    if not isinstance(raw_expr, str):
        raise ValueError("KPI formula must be a string.")
    cleaned = " ".join(raw_expr.replace("\x00", " ").split())
    if not cleaned:
        raise ValueError("KPI formula cannot be empty.")
    if len(cleaned) > max_length:
        raise ValueError(f"KPI formula exceeds maximum length ({max_length} chars).")

    tokens = _tokenize_outside_quotes(cleaned)
    if not tokens:
        raise ValueError("KPI formula cannot be empty.")

    depth = 0
    for idx, (kind, val) in enumerate(tokens):
        if kind == "word":
            low = val.lower()
            if low in _METRIC_FORBIDDEN_KEYWORDS:
                raise ValueError(f"Forbidden SQL keyword in KPI formula: {val.upper()}.")
            if low in _FORBIDDEN_FUNCTIONS or low.startswith(_FORBIDDEN_FUNC_PREFIXES):
                raise ValueError(f"Forbidden SQL function in KPI formula: {val}.")
        elif kind == "ident":
            low = val.lower()
            if low in _FORBIDDEN_FUNCTIONS or low.startswith(_FORBIDDEN_FUNC_PREFIXES):
                raise ValueError(f"Forbidden SQL function in KPI formula: {val}.")
        elif kind == "string":
            if _URI_SCHEME_RE.match(val.strip()) and idx > 0 and tokens[idx - 1] == ("punct", "("):
                raise ValueError("External URLs inside KPI formula calls are not allowed.")
        elif kind == "punct":
            if val == "(":
                depth += 1
            elif val == ")":
                depth -= 1
                if depth < 0:
                    raise ValueError("Unbalanced closing parenthesis ')' in KPI formula.")
    if depth != 0:
        raise ValueError("Unbalanced opening parenthesis '(' in KPI formula.")
    return cleaned


def extract_metric_identifiers(raw_expr: str) -> set[str]:
    """Extract lowercase column-like identifiers from a validated KPI expression."""
    try:
        tokens = _tokenize_outside_quotes(str(raw_expr or ""))
    except ValueError:
        return set()
    idents: set[str] = set()
    for idx, (kind, val) in enumerate(tokens):
        if kind == "ident":
            low = val.lower()
            if low and not (idx + 1 < len(tokens) and tokens[idx + 1] == ("punct", "(")):
                idents.add(low)
        elif kind == "word":
            low = val.lower()
            if low in _METRIC_CLAUSE_KEYWORDS:
                continue
            if idx + 1 < len(tokens) and tokens[idx + 1] == ("punct", "("):
                continue
            if low:
                idents.add(low)
    return idents
