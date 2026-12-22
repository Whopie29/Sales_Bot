"""
SQLAlchemy ORM models for the Sales Insights Assistant.

Includes:
- Sales schema: Region, Customer, Product, Order, OrderItem, ReturnRecord
- Conversation & Report persistence schema: Conversation, Message, GeneratedReport
"""

from datetime import date, datetime
from typing import List, Optional

from sqlalchemy import Date, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.connection import Base


class Region(Base):
    """Indian geographic sales region and assigned regional manager."""

    __tablename__ = "regions"

    region_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    region_name: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    regional_manager: Mapped[str] = mapped_column(String(100), nullable=False)

    customers: Mapped[List["Customer"]] = relationship(back_populates="region")


class Customer(Base):
    """Customer profile across Consumer, Corporate, Small Business, and Enterprise segments."""

    __tablename__ = "customers"

    customer_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_name: Mapped[str] = mapped_column(String(120), nullable=False)
    customer_segment: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    region_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("regions.region_id"), nullable=False, index=True
    )
    city: Mapped[str] = mapped_column(String(80), nullable=False)
    registration_date: Mapped[date] = mapped_column(Date, nullable=False)

    region: Mapped["Region"] = relationship(back_populates="customers")
    orders: Mapped[List["Order"]] = relationship(back_populates="customer")


class Product(Base):
    """Product catalog with INR unit cost and selling price."""

    __tablename__ = "products"

    product_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_name: Mapped[str] = mapped_column(String(120), nullable=False)
    category: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    unit_cost: Mapped[float] = mapped_column(Float, nullable=False)
    selling_price: Mapped[float] = mapped_column(Float, nullable=False)

    order_items: Mapped[List["OrderItem"]] = relationship(back_populates="product")


class Order(Base):
    """Customer order header record."""

    __tablename__ = "orders"

    order_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("customers.customer_id"), nullable=False, index=True
    )
    order_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    order_status: Mapped[str] = mapped_column(String(30), nullable=False, index=True)
    payment_method: Mapped[str] = mapped_column(String(40), nullable=False)

    customer: Mapped["Customer"] = relationship(back_populates="orders")
    items: Mapped[List["OrderItem"]] = relationship(back_populates="order")


class OrderItem(Base):
    """Line-item details for each order including discount, revenue, and cost in INR."""

    __tablename__ = "order_items"

    order_item_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("orders.order_id"), nullable=False, index=True
    )
    product_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("products.product_id"), nullable=False, index=True
    )
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[float] = mapped_column(Float, nullable=False)
    discount_percentage: Mapped[float] = mapped_column(Float, nullable=False)
    total_amount: Mapped[float] = mapped_column(Float, nullable=False)
    cost_amount: Mapped[float] = mapped_column(Float, nullable=False)

    order: Mapped["Order"] = relationship(back_populates="items")
    product: Mapped["Product"] = relationship(back_populates="order_items")
    return_record: Mapped[Optional["ReturnRecord"]] = relationship(
        back_populates="order_item", uselist=False
    )


class ReturnRecord(Base):
    """Product return and refund tracking linked to an order item."""

    __tablename__ = "returns"

    return_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_item_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("order_items.order_item_id"), unique=True, nullable=False, index=True
    )
    return_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    return_reason: Mapped[str] = mapped_column(String(100), nullable=False)
    refund_amount: Mapped[float] = mapped_column(Float, nullable=False)
    return_status: Mapped[str] = mapped_column(String(30), nullable=False)

    order_item: Mapped["OrderItem"] = relationship(back_populates="return_record")


class Conversation(Base):
    """Persistent conversation metadata for isolated chat threads."""

    __tablename__ = "conversations"

    conversation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False, default="New Conversation")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)

    messages: Mapped[List["Message"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )
    reports: Mapped[List["GeneratedReport"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )


class Message(Base):
    """Individual user or assistant message belonging to a conversation."""

    __tablename__ = "messages"
    __table_args__ = (Index("ix_messages_conv_time", "conversation_id", "timestamp"),)

    message_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.conversation_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    conversation: Mapped["Conversation"] = relationship(back_populates="messages")


class GeneratedReport(Base):
    """Persisted executive sales reports with human approval workflow state."""

    __tablename__ = "generated_reports"

    report_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.conversation_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    report_content: Mapped[str] = mapped_column(Text, nullable=False)
    report_status: Mapped[str] = mapped_column(String(30), nullable=False, default="draft")
    feedback: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    pdf_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    markdown_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    conversation: Mapped["Conversation"] = relationship(back_populates="reports")
