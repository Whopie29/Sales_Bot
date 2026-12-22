"""
Python-based Financial Calculator Tool for the Data Analyst Agent.

Performs deterministic arithmetic for percentages, growth rates, profit margins,
average order value, target achievement, return rates, and Indian Rupee (INR) formatting
instead of delegating financial calculations to an LLM.
"""

from typing import Union


Number = Union[int, float]


def format_inr(amount: Number, decimals: int = 2) -> str:
    """
    Format a number in Indian Rupee numbering system (e.g., ₹12,45,678.50).
    """
    value = float(amount)
    negative = value < 0
    value = abs(value)
    formatted = f"{value:.{decimals}f}"
    integer_part, _, frac_part = formatted.partition(".")

    if len(integer_part) > 3:
        last_three = integer_part[-3:]
        rest = integer_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        integer_part = ",".join(groups) + "," + last_three

    sign = "-" if negative else ""
    if decimals > 0:
        return f"{sign}₹{integer_part}.{frac_part}"
    return f"{sign}₹{integer_part}"


def format_inr_compact(amount: Number) -> str:
    """Format large INR sums cleanly into Crores / Lakhs for executive summaries."""
    value = float(amount)
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1_00_00_000:
        return f"{sign}₹{abs_val / 1_00_00_000:.2f} Cr"
    if abs_val >= 1_00_000:
        return f"{sign}₹{abs_val / 1_00_000:.2f} L"
    return format_inr(value)


class FinancialCalculator:
    """Deterministic Python calculator for sales KPIs and financial ratios."""

    @staticmethod
    def percentage(part: Number, whole: Number) -> float:
        """Compute (part / whole) * 100 rounded to 2 decimals."""
        if not whole:
            return 0.0
        return round((float(part) / float(whole)) * 100.0, 2)

    @staticmethod
    def growth_rate(previous_value: Number, current_value: Number) -> float:
        """Compute period-over-period growth percentage."""
        prev = float(previous_value)
        curr = float(current_value)
        if prev == 0.0:
            return 0.0 if curr == 0.0 else 100.0
        return round(((curr - prev) / prev) * 100.0, 2)

    @staticmethod
    def profit_margin(revenue: Number, profit: Number) -> float:
        """Compute Gross Margin (%) = (Gross Profit / Revenue) * 100."""
        if not revenue:
            return 0.0
        return round((float(profit) / float(revenue)) * 100.0, 2)

    @staticmethod
    def average_order_value(total_revenue: Number, total_orders: Number) -> float:
        """Compute Average Order Value (AOV) in INR."""
        if not total_orders:
            return 0.0
        return round(float(total_revenue) / float(total_orders), 2)

    @staticmethod
    def target_achievement(actual_value: Number, target_value: Number) -> float:
        """Compute Target Achievement (%) = (Actual / Target) * 100."""
        if not target_value:
            return 0.0
        return round((float(actual_value) / float(target_value)) * 100.0, 2)

    @staticmethod
    def return_rate(returned_items: Number, total_items: Number) -> float:
        """Compute Return Rate (%) = (Returned Items / Total Sold Items) * 100."""
        if not total_items:
            return 0.0
        return round((float(returned_items) / float(total_items)) * 100.0, 2)
