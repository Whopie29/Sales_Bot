"""Pydantic schemas for sales summary and dashboard analytics endpoints."""

from typing import List

from pydantic import BaseModel, Field


class RegionalMetric(BaseModel):
    region_name: str
    regional_manager: str
    orders: int
    revenue: float
    profit: float


class MonthlyMetric(BaseModel):
    month: str
    orders: int
    revenue: float
    profit: float


class TopProductMetric(BaseModel):
    product_id: int
    product_name: str
    category: str
    units_sold: int
    revenue: float
    profit: float


class SalesSummaryResponse(BaseModel):
    total_revenue: float
    total_profit: float
    gross_margin_pct: float
    total_orders: int
    total_customers: int
    average_order_value: float
    return_rate: float
    currency: str = Field(default="INR")
    regional_performance: List[RegionalMetric]
    monthly_trend: List[MonthlyMetric]
    top_products: List[TopProductMetric]
