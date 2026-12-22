"""
Safe Read-Only SQL Tool for the Data Analyst Agent.

Enforces multi-layer Python security checks BEFORE executing any query against SQLite:
1. Rejects SQL comments and multiple statements
2. Enforces SELECT / WITH-SELECT only
3. Blocks all DDL/DML/PRAGMA/ATTACH keywords
4. Enforces strict table allowlisting (excludes conversation/system tables)
5. Validates qualified column references against table schemas
6. Caps returned rows to SQL_MAX_ROWS
7. Enforces execution timeout via SQLite progress handler + read-only URI mode
"""

from dataclasses import dataclass
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from app.core.config import settings
from app.core.logging_config import get_logger
from app.database.connection import get_readonly_sqlite_connection


logger = get_logger("sql_tool")

ALLOWED_TABLES: Dict[str, Set[str]] = {
    "regions": {"region_id", "region_name", "regional_manager"},
    "customers": {
        "customer_id",
        "customer_name",
        "customer_segment",
        "region_id",
        "city",
        "registration_date",
    },
    "products": {
        "product_id",
        "product_name",
        "category",
        "unit_cost",
        "selling_price",
    },
    "orders": {
        "order_id",
        "customer_id",
        "order_date",
        "order_status",
        "payment_method",
    },
    "order_items": {
        "order_item_id",
        "order_id",
        "product_id",
        "quantity",
        "unit_price",
        "discount_percentage",
        "total_amount",
        "cost_amount",
    },
    "returns": {
        "return_id",
        "order_item_id",
        "return_date",
        "return_reason",
        "refund_amount",
        "return_status",
    },
}

BLOCKED_KEYWORDS = {
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "CREATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "REPLACE",
    "VACUUM",
    "REINDEX",
    "TRUNCATE",
    "EXEC",
    "EXECUTE",
    "LOAD_EXTENSION",
    "SQLITE_MASTER",
    "SQLITE_SCHEMA",
    "SQLITE_TEMP_MASTER",
}

_STRING_LITERAL_RE = re.compile(r"'([^']|'')*'")


class SQLSafetyError(ValueError):
    """Raised when an agent-generated SQL query violates security rules."""


@dataclass
class SQLQueryResult:
    """Structured result returned by safe SQL execution."""

    success: bool
    sql_query: str
    columns: List[str]
    rows: List[Dict[str, Any]]
    row_count: int
    execution_time_sec: float
    error: Optional[str] = None


def _strip_string_literals(sql: str) -> str:
    """Replace single-quoted string literals with empty placeholders for safe keyword scanning."""
    return _STRING_LITERAL_RE.sub("''", sql)


def _extract_cte_names(sql_no_strings: str) -> Set[str]:
    """Extract Common Table Expression names declared via WITH <name> AS (...)."""
    cte_names: Set[str] = set()
    if re.match(r"^\s*WITH\b", sql_no_strings, re.IGNORECASE):
        for match in re.finditer(
            r"(?:\bWITH\b|,)\s*([A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(",
            sql_no_strings,
            re.IGNORECASE,
        ):
            cte_names.add(match.group(1).lower())
    return cte_names


def _extract_table_aliases(
    sql_no_strings: str, cte_names: Set[str]
) -> Tuple[Set[str], Dict[str, str]]:
    """
    Extract referenced table names and alias->table mappings from FROM / JOIN clauses.
    """
    referenced_tables: Set[str] = set()
    alias_to_table: Dict[str, str] = {}

    pattern = re.compile(
        r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)"
        r"(?:\s+(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*))?",
        re.IGNORECASE,
    )
    sql_clauses = {
        "WHERE", "ON", "JOIN", "LEFT", "RIGHT", "INNER", "OUTER", "CROSS",
        "GROUP", "ORDER", "HAVING", "LIMIT", "UNION", "EXCEPT", "INTERSECT",
        "SET", "VALUES", "SELECT",
    }

    for match in pattern.finditer(sql_no_strings):
        table_name = match.group(1).lower()
        referenced_tables.add(table_name)
        alias = match.group(2)
        if alias and alias.upper() not in sql_clauses:
            alias_to_table[alias.lower()] = table_name
        alias_to_table[table_name] = table_name

    # Ignore CTE names when checking table allowlist
    unknown_tables = referenced_tables - set(ALLOWED_TABLES.keys()) - cte_names
    if unknown_tables:
        raise SQLSafetyError(
            f"Access to table(s) {sorted(unknown_tables)} is not permitted."
        )

    return referenced_tables, alias_to_table


def validate_and_sanitize_sql(
    raw_sql: str, max_rows: Optional[int] = None
) -> str:
    """
    Validate an LLM-generated SQL query and enforce row limits.

    Raises SQLSafetyError if any rule is violated.
    Returns a clean SQL string ready for read-only execution.
    """
    if not raw_sql or not raw_sql.strip():
        raise SQLSafetyError("SQL query cannot be empty.")

    # Remove optional markdown SQL fences if an LLM accidentally emits them
    sql = raw_sql.strip()
    sql = re.sub(r"^```(?:sql)?\s*", "", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\s*```$", "", sql).strip()

    # Reject SQL comments to avoid comment-based obfuscation
    if "--" in sql or "/*" in sql or "*/" in sql:
        raise SQLSafetyError("SQL comments are not allowed in generated queries.")

    # Reject multiple statements (allow at most one trailing semicolon)
    sql_no_trailing_semi = sql.rstrip()
    if sql_no_trailing_semi.endswith(";"):
        sql_no_trailing_semi = sql_no_trailing_semi[:-1].rstrip()

    no_strings = _strip_string_literals(sql_no_trailing_semi)
    if ";" in no_strings:
        raise SQLSafetyError("Multiple SQL statements are not allowed.")

    # Must begin with SELECT or WITH
    if not re.match(r"^\s*(SELECT|WITH)\b", no_strings, re.IGNORECASE):
        raise SQLSafetyError("Only SELECT queries are permitted.")

    # Block dangerous keywords
    tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", no_strings.upper()))
    found_blocked = tokens.intersection(BLOCKED_KEYWORDS)
    if found_blocked:
        raise SQLSafetyError(
            f"Blocked SQL keyword(s) detected: {', '.join(sorted(found_blocked))}."
        )

    # Validate tables against allowlist
    cte_names = _extract_cte_names(no_strings)
    referenced_tables, alias_to_table = _extract_table_aliases(no_strings, cte_names)
    if not referenced_tables:
        raise SQLSafetyError("Query must reference at least one allowed sales table.")

    # Validate qualified table.column references against schema allowlist
    for match in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_*]*)\b", no_strings
    ):
        qualifier = match.group(1).lower()
        col_name = match.group(2).lower()
        if col_name == "*":
            continue
        resolved_table = alias_to_table.get(qualifier, qualifier)
        if resolved_table in ALLOWED_TABLES:
            if col_name not in ALLOWED_TABLES[resolved_table]:
                raise SQLSafetyError(
                    f"Column '{col_name}' does not exist on allowed table '{resolved_table}'."
                )

    # Enforce row limit
    limit_cap = max_rows or settings.SQL_MAX_ROWS
    limit_match = re.search(r"\bLIMIT\s+(\d+)\s*$", no_strings, re.IGNORECASE)
    if limit_match:
        requested_limit = int(limit_match.group(1))
        if requested_limit > limit_cap:
            sql_no_trailing_semi = re.sub(
                r"\bLIMIT\s+\d+\s*$",
                f"LIMIT {limit_cap}",
                sql_no_trailing_semi,
                flags=re.IGNORECASE,
            )
    else:
        sql_no_trailing_semi = f"{sql_no_trailing_semi}\nLIMIT {limit_cap}"

    return sql_no_trailing_semi


def execute_safe_sql(
    raw_sql: str,
    *,
    db_path: Optional[Path] = None,
    max_rows: Optional[int] = None,
    timeout_seconds: Optional[int] = None,
) -> SQLQueryResult:
    """
    Validate and execute a read-only SQL SELECT query against SQLite.

    Returns a structured SQLQueryResult without raising raw SQLite internals to callers.
    """
    start_time = time.perf_counter()
    try:
        safe_sql = validate_and_sanitize_sql(raw_sql, max_rows=max_rows)
    except SQLSafetyError as exc:
        logger.warning("SQL validation rejected query: %s | reason=%s", raw_sql, exc)
        return SQLQueryResult(
            success=False,
            sql_query=raw_sql,
            columns=[],
            rows=[],
            row_count=0,
            execution_time_sec=round(time.perf_counter() - start_time, 4),
            error=str(exc),
        )

    timeout = timeout_seconds or settings.SQL_TIMEOUT_SECONDS
    deadline = time.monotonic() + timeout
    conn = None
    try:
        conn = get_readonly_sqlite_connection(db_path=db_path)

        # Interrupt long-running queries if they exceed SQL_TIMEOUT_SECONDS
        def _progress_handler() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_progress_handler, 10000)
        cursor = conn.execute(safe_sql)
        columns = [desc[0] for desc in (cursor.description or [])]
        fetched = cursor.fetchmany(max_rows or settings.SQL_MAX_ROWS)
        rows = [dict(zip(columns, row)) for row in fetched]
        elapsed = round(time.perf_counter() - start_time, 4)

        logger.info(
            "SQL_EXECUTED rows=%d elapsed=%.4fs sql=%s",
            len(rows),
            elapsed,
            " ".join(safe_sql.split()),
        )
        return SQLQueryResult(
            success=True,
            sql_query=safe_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            execution_time_sec=elapsed,
        )
    except Exception as exc:
        elapsed = round(time.perf_counter() - start_time, 4)
        logger.error("SQL execution failed: %s | sql=%s", exc, safe_sql)
        return SQLQueryResult(
            success=False,
            sql_query=safe_sql,
            columns=[],
            rows=[],
            row_count=0,
            execution_time_sec=elapsed,
            error=f"Database query failed: {exc}",
        )
    finally:
        if conn is not None:
            conn.close()
