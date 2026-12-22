"""Unit tests for synthetic Indian sales database quality and OOP repositories."""

from datetime import date

import pytest
from sqlalchemy import func, select

from app.database.connection import SessionLocal
from app.database.models import Customer, Order, OrderItem, Product, Region, ReturnRecord
from app.database.repositories import (
    CustomerRepository,
    OrderRepository,
    ProductRepository,
    RegionRepository,
    ReturnRepository,
)
from app.database.seed_database import seed_database


@pytest.fixture(scope="module")
def db_session():
    seed_database()
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def test_minimum_row_counts(db_session):
    assert RegionRepository(db_session).count() == 5
    assert CustomerRepository(db_session).count() >= 1000
    assert ProductRepository(db_session).count() >= 100
    assert OrderRepository(db_session).count() >= 50000
    assert db_session.scalar(select(func.count(OrderItem.order_item_id))) >= 50000
    assert ReturnRepository(db_session).count() > 1000


def test_date_span_at_least_12_months(db_session):
    min_date, max_date = db_session.execute(
        select(func.min(Order.order_date), func.max(Order.order_date))
    ).one()
    assert isinstance(min_date, date) and isinstance(max_date, date)
    assert (max_date - min_date).days >= 365


def test_financial_calculations_and_return_integrity(db_session):
    sample_items = db_session.scalars(select(OrderItem).limit(200)).all()
    for item in sample_items:
        expected_total = round(
            item.quantity * item.unit_price * (1.0 - item.discount_percentage / 100.0),
            2,
        )
        assert abs(item.total_amount - expected_total) < 0.02
        assert item.cost_amount > 0

    sample_returns = db_session.scalars(select(ReturnRecord).limit(200)).all()
    for ret in sample_returns:
        order_item = db_session.get(OrderItem, ret.order_item_id)
        assert order_item is not None
        order = db_session.get(Order, order_item.order_id)
        assert order is not None
        assert ret.return_date >= order.order_date
        assert ret.refund_amount <= order_item.total_amount + 0.01


def test_indian_theme_data(db_session):
    regions = {r.region_name for r in RegionRepository(db_session).list_all()}
    assert regions == {"North", "South", "East", "West", "Central"}

    cities = {c.city for c in CustomerRepository(db_session).list_all(limit=1000)}
    assert {"Mumbai", "Bengaluru", "New Delhi", "Kolkata", "Indore"}.issubset(cities)

    payment_methods = set(
        db_session.scalars(select(func.distinct(Order.payment_method))).all()
    )
    assert "UPI" in payment_methods
    assert "NEFT/RTGS" in payment_methods


def test_repositories_analytical_queries(db_session):
    order_repo = OrderRepository(db_session)
    summary = order_repo.get_sales_summary()
    assert summary["total_revenue"] > 0
    assert summary["total_profit"] > 0
    assert summary["currency"] == "INR"

    regional = order_repo.get_regional_performance()
    assert len(regional) == 5

    monthly = order_repo.get_monthly_revenue_trend()
    assert len(monthly) >= 12

    top_north = ProductRepository(db_session).get_top_products_by_revenue(
        limit=5, region_name="North"
    )
    assert len(top_north) == 5
    assert top_north[0]["revenue"] >= top_north[1]["revenue"]

    top_customers = CustomerRepository(db_session).get_top_customers_by_revenue(limit=10)
    assert len(top_customers) == 10

    ret_reasons = ReturnRepository(db_session).get_returns_by_reason()
    assert len(ret_reasons) >= 3
