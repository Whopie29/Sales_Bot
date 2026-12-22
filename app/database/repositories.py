"""
Object-oriented Repository pattern over SQLAlchemy ORM models.

Provides clean, reusable CRUD and analytical read operations for
Regions, Customers, Products, Orders, and Returns.
"""

from datetime import date
from typing import Any, Dict, Generic, List, Optional, Type, TypeVar

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.database.models import Customer, Order, OrderItem, Product, Region, ReturnRecord


ModelType = TypeVar("ModelType")


class BaseRepository(Generic[ModelType]):
    """Generic base repository providing common CRUD and count operations."""

    def __init__(self, session: Session, model: Type[ModelType]) -> None:
        self.session = session
        self.model = model

    def get_by_id(self, record_id: Any) -> Optional[ModelType]:
        """Fetch a single entity by its primary key."""
        return self.session.get(self.model, record_id)

    def list_all(self, limit: int = 100, offset: int = 0) -> List[ModelType]:
        """List entities with pagination."""
        stmt = select(self.model).offset(offset).limit(limit)
        return list(self.session.scalars(stmt).all())

    def count(self) -> int:
        """Return total number of rows for this model."""
        stmt = select(func.count()).select_from(self.model)
        return int(self.session.scalar(stmt) or 0)

    def create(self, entity: ModelType, commit: bool = True) -> ModelType:
        """Insert a new entity into the database."""
        self.session.add(entity)
        if commit:
            self.session.commit()
            self.session.refresh(entity)
        return entity

    def delete(self, entity: ModelType, commit: bool = True) -> None:
        """Delete an entity from the database."""
        self.session.delete(entity)
        if commit:
            self.session.commit()


class RegionRepository(BaseRepository[Region]):
    """Repository for Indian sales regions."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Region)

    def get_by_name(self, region_name: str) -> Optional[Region]:
        stmt = select(Region).where(func.lower(Region.region_name) == region_name.lower())
        return self.session.scalar(stmt)


class CustomerRepository(BaseRepository[Customer]):
    """Repository for customer lookups and customer-level revenue analytics."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Customer)

    def get_by_region(self, region_name: str, limit: int = 100) -> List[Customer]:
        stmt = (
            select(Customer)
            .join(Region, Customer.region_id == Region.region_id)
            .where(func.lower(Region.region_name) == region_name.lower())
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def get_by_segment(self, segment: str, limit: int = 100) -> List[Customer]:
        stmt = (
            select(Customer)
            .where(func.lower(Customer.customer_segment) == segment.lower())
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def get_top_customers_by_revenue(self, limit: int = 10) -> List[Dict[str, Any]]:
        stmt = (
            select(
                Customer.customer_id,
                Customer.customer_name,
                Customer.customer_segment,
                Customer.city,
                Region.region_name,
                func.count(func.distinct(Order.order_id)).label("order_count"),
                func.round(func.coalesce(func.sum(OrderItem.total_amount), 0.0), 2).label(
                    "total_revenue"
                ),
            )
            .join(Region, Customer.region_id == Region.region_id)
            .join(Order, Order.customer_id == Customer.customer_id)
            .join(OrderItem, OrderItem.order_id == Order.order_id)
            .where(Order.order_status != "Cancelled")
            .group_by(
                Customer.customer_id,
                Customer.customer_name,
                Customer.customer_segment,
                Customer.city,
                Region.region_name,
            )
            .order_by(desc("total_revenue"))
            .limit(limit)
        )
        return [dict(row._mapping) for row in self.session.execute(stmt).all()]


class ProductRepository(BaseRepository[Product]):
    """Repository for product catalog queries and product performance metrics."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Product)

    def get_by_category(self, category: str, limit: int = 100) -> List[Product]:
        stmt = (
            select(Product)
            .where(func.lower(Product.category) == category.lower())
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def get_top_products_by_revenue(
        self, limit: int = 5, region_name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        stmt = (
            select(
                Product.product_id,
                Product.product_name,
                Product.category,
                func.sum(OrderItem.quantity).label("units_sold"),
                func.round(func.sum(OrderItem.total_amount), 2).label("revenue"),
                func.round(
                    func.sum(OrderItem.total_amount - OrderItem.cost_amount), 2
                ).label("profit"),
            )
            .join(OrderItem, OrderItem.product_id == Product.product_id)
            .join(Order, Order.order_id == OrderItem.order_id)
            .join(Customer, Customer.customer_id == Order.customer_id)
            .join(Region, Region.region_id == Customer.region_id)
            .where(Order.order_status != "Cancelled")
        )
        if region_name:
            stmt = stmt.where(func.lower(Region.region_name) == region_name.lower())

        stmt = (
            stmt.group_by(Product.product_id, Product.product_name, Product.category)
            .order_by(desc("revenue"))
            .limit(limit)
        )
        return [dict(row._mapping) for row in self.session.execute(stmt).all()]


class OrderRepository(BaseRepository[Order]):
    """Repository for order analytics, KPI summaries, and regional/monthly trends."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Order)

    def get_sales_summary(self) -> Dict[str, Any]:
        """Compute headline sales KPIs across all non-cancelled orders."""
        totals_stmt = (
            select(
                func.count(func.distinct(Order.order_id)).label("total_orders"),
                func.round(func.coalesce(func.sum(OrderItem.total_amount), 0.0), 2).label(
                    "total_revenue"
                ),
                func.round(
                    func.coalesce(
                        func.sum(OrderItem.total_amount - OrderItem.cost_amount), 0.0
                    ),
                    2,
                ).label("total_profit"),
                func.count(OrderItem.order_item_id).label("total_order_items"),
            )
            .join(OrderItem, OrderItem.order_id == Order.order_id)
            .where(Order.order_status != "Cancelled")
        )
        totals = dict(self.session.execute(totals_stmt).one()._mapping)

        total_customers = int(
            self.session.scalar(select(func.count(Customer.customer_id))) or 0
        )
        total_returns = int(
            self.session.scalar(select(func.count(ReturnRecord.return_id))) or 0
        )
        total_items = int(totals["total_order_items"] or 0)
        total_orders = int(totals["total_orders"] or 0)
        total_revenue = float(totals["total_revenue"] or 0.0)
        total_profit = float(totals["total_profit"] or 0.0)

        return_rate = round((total_returns / total_items) * 100.0, 2) if total_items else 0.0
        avg_order_value = round(total_revenue / total_orders, 2) if total_orders else 0.0
        gross_margin_pct = (
            round((total_profit / total_revenue) * 100.0, 2) if total_revenue else 0.0
        )

        return {
            "total_revenue": total_revenue,
            "total_profit": total_profit,
            "gross_margin_pct": gross_margin_pct,
            "total_orders": total_orders,
            "total_customers": total_customers,
            "average_order_value": avg_order_value,
            "return_rate": return_rate,
            "currency": "INR",
        }

    def get_regional_performance(self) -> List[Dict[str, Any]]:
        """Aggregate revenue, profit, and orders by Indian sales region."""
        stmt = (
            select(
                Region.region_name,
                Region.regional_manager,
                func.count(func.distinct(Order.order_id)).label("orders"),
                func.round(func.coalesce(func.sum(OrderItem.total_amount), 0.0), 2).label(
                    "revenue"
                ),
                func.round(
                    func.coalesce(
                        func.sum(OrderItem.total_amount - OrderItem.cost_amount), 0.0
                    ),
                    2,
                ).label("profit"),
            )
            .join(Customer, Customer.region_id == Region.region_id)
            .join(Order, Order.customer_id == Customer.customer_id)
            .join(OrderItem, OrderItem.order_id == Order.order_id)
            .where(Order.order_status != "Cancelled")
            .group_by(Region.region_name, Region.regional_manager)
            .order_by(desc("revenue"))
        )
        return [dict(row._mapping) for row in self.session.execute(stmt).all()]

    def get_monthly_revenue_trend(self) -> List[Dict[str, Any]]:
        """Aggregate monthly revenue, profit, and order count ordered chronologically."""
        month_expr = func.strftime("%Y-%m", Order.order_date)
        stmt = (
            select(
                month_expr.label("month"),
                func.count(func.distinct(Order.order_id)).label("orders"),
                func.round(func.coalesce(func.sum(OrderItem.total_amount), 0.0), 2).label(
                    "revenue"
                ),
                func.round(
                    func.coalesce(
                        func.sum(OrderItem.total_amount - OrderItem.cost_amount), 0.0
                    ),
                    2,
                ).label("profit"),
            )
            .join(OrderItem, OrderItem.order_id == Order.order_id)
            .where(Order.order_status != "Cancelled")
            .group_by(month_expr)
            .order_by(month_expr)
        )
        return [dict(row._mapping) for row in self.session.execute(stmt).all()]

    def get_orders_in_date_range(
        self, start_date: date, end_date: date, limit: int = 100
    ) -> List[Order]:
        stmt = (
            select(Order)
            .where(Order.order_date >= start_date, Order.order_date <= end_date)
            .order_by(Order.order_date.desc())
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())


class ReturnRepository(BaseRepository[ReturnRecord]):
    """Repository for return and refund analytics."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, ReturnRecord)

    def get_return_stats(self) -> Dict[str, Any]:
        stmt = select(
            func.count(ReturnRecord.return_id).label("total_returns"),
            func.round(func.coalesce(func.sum(ReturnRecord.refund_amount), 0.0), 2).label(
                "total_refunds"
            ),
        )
        return dict(self.session.execute(stmt).one()._mapping)

    def get_returns_by_reason(self) -> List[Dict[str, Any]]:
        stmt = (
            select(
                ReturnRecord.return_reason,
                func.count(ReturnRecord.return_id).label("return_count"),
                func.round(func.coalesce(func.sum(ReturnRecord.refund_amount), 0.0), 2).label(
                    "refund_amount"
                ),
            )
            .group_by(ReturnRecord.return_reason)
            .order_by(desc("return_count"))
        )
        return [dict(row._mapping) for row in self.session.execute(stmt).all()]
