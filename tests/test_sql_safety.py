"""Unit tests for SQL safety validation, read-only execution, and Python calculator."""

import pytest

from app.database.seed_database import seed_database
from app.tools.calculator_tool import FinancialCalculator, format_inr, format_inr_compact
from app.tools.sql_tool import SQLSafetyError, execute_safe_sql, validate_and_sanitize_sql


@pytest.fixture(scope="module", autouse=True)
def ensure_db():
    seed_database()


def test_valid_select_passes_and_caps_limit():
    sql = validate_and_sanitize_sql(
        "SELECT region_name, regional_manager FROM regions"
    )
    assert "LIMIT 100" in sql

    sql_over_limit = validate_and_sanitize_sql(
        "SELECT product_name FROM products LIMIT 500", max_rows=50
    )
    assert sql_over_limit.endswith("LIMIT 50")


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE orders",
        "DELETE FROM customers WHERE customer_id = 1",
        "UPDATE products SET selling_price = 1",
        "INSERT INTO regions VALUES (99, 'X', 'Y')",
        "ALTER TABLE orders ADD COLUMN hack TEXT",
        "CREATE TABLE evil (id INT)",
        "ATTACH DATABASE '/tmp/x.db' AS evil",
        "PRAGMA table_info(orders)",
        "SELECT * FROM orders; DROP TABLE orders",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM conversations",
        "SELECT * FROM messages",
        "SELECT * FROM orders -- comment injection",
        "SELECT /* block */ * FROM orders",
        "SELECT o.nonexistent_col FROM orders o",
    ],
)
def test_dangerous_and_unauthorized_sql_rejected(bad_sql):
    with pytest.raises(SQLSafetyError):
        validate_and_sanitize_sql(bad_sql)

    result = execute_safe_sql(bad_sql)
    assert result.success is False
    assert result.error is not None


def test_safe_sql_executes_against_sqlite():
    query = """
    SELECT r.region_name, ROUND(SUM(oi.total_amount), 2) AS revenue
    FROM regions r
    JOIN customers c ON c.region_id = r.region_id
    JOIN orders o ON o.customer_id = c.customer_id
    JOIN order_items oi ON oi.order_id = o.order_id
    WHERE o.order_status != 'Cancelled'
    GROUP BY r.region_name
    ORDER BY revenue DESC
    """
    result = execute_safe_sql(query)
    assert result.success is True
    assert result.row_count == 5
    assert result.rows[0]["region_name"] == "West"
    assert result.rows[0]["revenue"] > 0


def test_financial_calculator_and_inr_formatting():
    calc = FinancialCalculator()
    assert calc.percentage(25, 200) == 12.5
    assert calc.growth_rate(100, 125) == 25.0
    assert calc.profit_margin(1000, 220) == 22.0
    assert calc.average_order_value(100000, 4) == 25000.0
    assert calc.target_achievement(90, 100) == 90.0
    assert calc.return_rate(4, 100) == 4.0

    assert format_inr(1245678.5) == "₹12,45,678.50"
    assert format_inr_compact(152100000) == "₹15.21 Cr"
    assert format_inr_compact(450000) == "₹4.50 L"
