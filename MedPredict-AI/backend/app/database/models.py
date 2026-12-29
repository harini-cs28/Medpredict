"""SQLAlchemy 2.x ORM models for MedPredict AI PostgreSQL database.

Tables:
  1. suppliers
  2. medicines
  3. demand_history
  4. inventory_history
  5. purchase_orders
  6. stockout_events
  7. shortage_predictions
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.base import Base


class Supplier(Base):
    """Pharmaceutical supplier master records and baseline delivery behavior."""

    __tablename__ = "suppliers"
    __table_args__ = (
        CheckConstraint("expected_lead_time_days >= 1", name="lead_time_positive"),
        CheckConstraint("delay_probability >= 0 AND delay_probability <= 1", name="delay_prob_range"),
        CheckConstraint("mean_delay_days >= 0", name="mean_delay_nonneg"),
        CheckConstraint("max_delay_days >= 0", name="max_delay_nonneg"),
        CheckConstraint(
            "partial_delivery_probability >= 0 AND partial_delivery_probability <= 1",
            name="partial_prob_range",
        ),
        CheckConstraint("min_fill_rate > 0 AND min_fill_rate <= 1", name="min_fill_rate_range"),
        CheckConstraint("reliability_score >= 0 AND reliability_score <= 100", name="reliability_range"),
    )

    supplier_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    supplier_name: Mapped[str] = mapped_column(String(150), nullable=False, unique=True)
    region: Mapped[str] = mapped_column(String(100), nullable=False)
    expected_lead_time_days: Mapped[int] = mapped_column(Integer, nullable=False)
    delay_probability: Mapped[float] = mapped_column(Float, nullable=False)
    mean_delay_days: Mapped[float] = mapped_column(Float, nullable=False)
    max_delay_days: Mapped[int] = mapped_column(Integer, nullable=False)
    partial_delivery_probability: Mapped[float] = mapped_column(Float, nullable=False)
    min_fill_rate: Mapped[float] = mapped_column(Float, nullable=False)
    reliability_score: Mapped[float] = mapped_column(Float, nullable=False)
    contact_email: Mapped[str | None] = mapped_column(String(200), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    medicines: Mapped[list[Medicine]] = relationship(back_populates="primary_supplier")
    purchase_orders: Mapped[list[PurchaseOrder]] = relationship(back_populates="supplier")


class Medicine(Base):
    """Medicine catalog and inventory replenishment policy parameters."""

    __tablename__ = "medicines"
    __table_args__ = (
        CheckConstraint("unit_cost >= 0", name="unit_cost_nonneg"),
        CheckConstraint("shelf_life_days > 0", name="shelf_life_positive"),
        CheckConstraint("base_daily_demand >= 0", name="base_demand_nonneg"),
        CheckConstraint("reorder_point >= 0", name="reorder_point_nonneg"),
        CheckConstraint("target_stock_level >= reorder_point", name="target_gte_reorder"),
        CheckConstraint("min_order_quantity > 0", name="moq_positive"),
        CheckConstraint("safety_stock_days >= 0", name="safety_days_nonneg"),
    )

    medicine_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    medicine_name: Mapped[str] = mapped_column(String(150), nullable=False, unique=True)
    generic_name: Mapped[str] = mapped_column(String(150), nullable=False)
    category: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    dosage_form: Mapped[str] = mapped_column(String(60), nullable=False)
    unit_of_measure: Mapped[str] = mapped_column(String(40), nullable=False)
    unit_cost: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    is_critical: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    shelf_life_days: Mapped[int] = mapped_column(Integer, nullable=False)
    primary_supplier_id: Mapped[str] = mapped_column(
        String(20),
        ForeignKey("suppliers.supplier_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    base_daily_demand: Mapped[float] = mapped_column(Float, nullable=False)
    demand_pattern: Mapped[str] = mapped_column(String(40), nullable=False)
    reorder_point: Mapped[int] = mapped_column(Integer, nullable=False)
    target_stock_level: Mapped[int] = mapped_column(Integer, nullable=False)
    min_order_quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    safety_stock_days: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    primary_supplier: Mapped[Supplier] = relationship(back_populates="medicines")
    demand_records: Mapped[list[DemandHistory]] = relationship(back_populates="medicine")
    inventory_records: Mapped[list[InventoryHistory]] = relationship(back_populates="medicine")
    purchase_orders: Mapped[list[PurchaseOrder]] = relationship(back_populates="medicine")
    stockout_events: Mapped[list[StockoutEvent]] = relationship(back_populates="medicine")
    shortage_predictions: Mapped[list[ShortagePrediction]] = relationship(back_populates="medicine")


class DemandHistory(Base):
    """Daily requested, dispensed, and unmet patient demand per medicine."""

    __tablename__ = "demand_history"
    __table_args__ = (
        UniqueConstraint(
            "medicine_id", "pharmacy_id", "record_date", name="uq_demand_history_med_pharm_date"
        ),
        CheckConstraint("requested_quantity >= 0", name="requested_nonneg"),
        CheckConstraint("dispensed_quantity >= 0", name="dispensed_nonneg"),
        CheckConstraint("unmet_demand >= 0", name="unmet_nonneg"),
        CheckConstraint("dispensed_quantity <= requested_quantity", name="dispensed_lte_requested"),
        CheckConstraint(
            "unmet_demand = requested_quantity - dispensed_quantity", name="unmet_balance"
        ),
        CheckConstraint("day_of_week >= 0 AND day_of_week <= 6", name="weekday_range"),
        CheckConstraint("month >= 1 AND month <= 12", name="month_range"),
        Index("ix_demand_history_med_date", "medicine_id", "record_date"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    medicine_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("medicines.medicine_id", ondelete="CASCADE"), nullable=False
    )
    pharmacy_id: Mapped[str] = mapped_column(String(30), nullable=False, default="PHARM-001")
    record_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    requested_quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    dispensed_quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unmet_demand: Mapped[int] = mapped_column(Integer, nullable=False)
    is_surge_day: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    day_of_week: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    month: Mapped[int] = mapped_column(SmallInteger, nullable=False)

    medicine: Mapped[Medicine] = relationship(back_populates="demand_records")


class InventoryHistory(Base):
    """Daily inventory balance snapshot enforcing exact stock accounting equations."""

    __tablename__ = "inventory_history"
    __table_args__ = (
        UniqueConstraint(
            "medicine_id", "pharmacy_id", "record_date", name="uq_inventory_history_med_pharm_date"
        ),
        CheckConstraint("opening_stock >= 0", name="opening_nonneg"),
        CheckConstraint("received_quantity >= 0", name="received_nonneg"),
        CheckConstraint("dispensed_quantity >= 0", name="dispensed_nonneg"),
        CheckConstraint("damaged_quantity >= 0", name="damaged_nonneg"),
        CheckConstraint("closing_stock >= 0", name="closing_nonneg"),
        CheckConstraint("reserved_stock >= 0", name="reserved_nonneg"),
        CheckConstraint("available_stock >= 0", name="available_nonneg"),
        CheckConstraint("in_transit_quantity >= 0", name="in_transit_nonneg"),
        CheckConstraint(
            "closing_stock = opening_stock + received_quantity - dispensed_quantity - damaged_quantity",
            name="closing_balance",
        ),
        CheckConstraint(
            "available_stock = closing_stock - reserved_stock",
            name="available_balance",
        ),
        Index("ix_inventory_history_med_date", "medicine_id", "record_date"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    medicine_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("medicines.medicine_id", ondelete="CASCADE"), nullable=False
    )
    pharmacy_id: Mapped[str] = mapped_column(String(30), nullable=False, default="PHARM-001")
    record_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    opening_stock: Mapped[int] = mapped_column(Integer, nullable=False)
    received_quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    dispensed_quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    damaged_quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    closing_stock: Mapped[int] = mapped_column(Integer, nullable=False)
    reserved_stock: Mapped[int] = mapped_column(Integer, nullable=False)
    available_stock: Mapped[int] = mapped_column(Integer, nullable=False)
    in_transit_quantity: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    medicine: Mapped[Medicine] = relationship(back_populates="inventory_records")


class PurchaseOrder(Base):
    """Replenishment purchase orders with non-leaking pending delivery fields."""

    __tablename__ = "purchase_orders"
    __table_args__ = (
        CheckConstraint("expected_lead_time_days >= 0", name="expected_lt_nonneg"),
        CheckConstraint("ordered_quantity > 0", name="ordered_qty_positive"),
        CheckConstraint("received_quantity >= 0", name="received_qty_nonneg"),
        CheckConstraint("received_quantity <= ordered_quantity", name="received_lte_ordered"),
        CheckConstraint("delay_days IS NULL OR delay_days >= 0", name="delay_days_nonneg"),
        CheckConstraint("expected_delivery_date >= order_date", name="expected_date_gte_order"),
        CheckConstraint(
            "actual_delivery_date IS NULL OR actual_delivery_date >= order_date",
            name="actual_date_gte_order",
        ),
        CheckConstraint(
            "status IN ('pending', 'delivered', 'partial', 'cancelled')",
            name="valid_status",
        ),
        CheckConstraint(
            "status != 'pending' OR (actual_delivery_date IS NULL AND received_quantity = 0 "
            "AND delay_days IS NULL AND is_delayed IS NULL AND is_partial IS NULL)",
            name="pending_no_delivery_outcome",
        ),
        Index("ix_purchase_orders_med_order_date", "medicine_id", "order_date"),
        Index("ix_purchase_orders_sup_delivery_date", "supplier_id", "actual_delivery_date"),
    )

    po_id: Mapped[str] = mapped_column(String(30), primary_key=True)
    pharmacy_id: Mapped[str] = mapped_column(String(30), nullable=False, default="PHARM-001")
    supplier_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("suppliers.supplier_id", ondelete="RESTRICT"), nullable=False, index=True
    )
    medicine_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("medicines.medicine_id", ondelete="RESTRICT"), nullable=False, index=True
    )
    order_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    expected_lead_time_days: Mapped[int] = mapped_column(Integer, nullable=False)
    expected_delivery_date: Mapped[date] = mapped_column(Date, nullable=False)
    actual_delivery_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    ordered_quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    received_quantity: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    delay_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_delayed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    is_partial: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, index=True)

    supplier: Mapped[Supplier] = relationship(back_populates="purchase_orders")
    medicine: Mapped[Medicine] = relationship(back_populates="purchase_orders")


class StockoutEvent(Base):
    """Ground-truth stockout events derived independently from unmet demand."""

    __tablename__ = "stockout_events"
    __table_args__ = (
        UniqueConstraint(
            "medicine_id", "pharmacy_id", "event_date", name="uq_stockout_events_med_pharm_date"
        ),
        CheckConstraint(
            "stockout_type IN ('full_stockout', 'partial_stockout')",
            name="valid_stockout_type",
        ),
        CheckConstraint("closing_stock >= 0", name="closing_nonneg"),
        CheckConstraint("available_stock >= 0", name="available_nonneg"),
        CheckConstraint("requested_quantity >= 0", name="requested_nonneg"),
        CheckConstraint("dispensed_quantity >= 0", name="dispensed_nonneg"),
        CheckConstraint("unmet_demand > 0", name="unmet_positive"),
        CheckConstraint(
            "unmet_demand = requested_quantity - dispensed_quantity",
            name="unmet_balance",
        ),
        CheckConstraint("duration_days >= 1", name="duration_positive"),
        Index("ix_stockout_events_med_date", "medicine_id", "event_date"),
    )

    event_id: Mapped[str] = mapped_column(String(30), primary_key=True)
    medicine_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("medicines.medicine_id", ondelete="CASCADE"), nullable=False, index=True
    )
    pharmacy_id: Mapped[str] = mapped_column(String(30), nullable=False, default="PHARM-001")
    event_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    stockout_type: Mapped[str] = mapped_column(String(30), nullable=False)
    closing_stock: Mapped[int] = mapped_column(Integer, nullable=False)
    available_stock: Mapped[int] = mapped_column(Integer, nullable=False)
    requested_quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    dispensed_quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unmet_demand: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_days: Mapped[int] = mapped_column(Integer, nullable=False)
    trigger_cause: Mapped[str] = mapped_column(String(50), nullable=False, index=True)

    medicine: Mapped[Medicine] = relationship(back_populates="stockout_events")


class ShortagePrediction(Base):
    """Persisted ML early-warning shortage predictions (distinct from actual stockouts)."""

    __tablename__ = "shortage_predictions"
    __table_args__ = (
        UniqueConstraint(
            "medicine_id",
            "prediction_date",
            "horizon_days",
            "model_name",
            "model_version",
            "is_simulation",
            name="uq_shortage_predictions_key",
        ),
        CheckConstraint("horizon_days IN (7, 14, 30)", name="valid_horizon"),
        CheckConstraint(
            "shortage_probability >= 0 AND shortage_probability <= 1",
            name="probability_range",
        ),
        CheckConstraint(
            "risk_level IN ('Low', 'Medium', 'High', 'Critical')",
            name="valid_risk_level",
        ),
        CheckConstraint(
            "stock_coverage_days IS NULL OR stock_coverage_days >= 0",
            name="coverage_nonneg",
        ),
        CheckConstraint(
            "expected_lead_time_days IS NULL OR expected_lead_time_days >= 0",
            name="lead_time_nonneg",
        ),
        CheckConstraint(
            "forecasted_demand IS NULL OR forecasted_demand >= 0",
            name="forecast_nonneg",
        ),
        Index(
            "ix_shortage_predictions_date_horizon_risk",
            "prediction_date",
            "horizon_days",
            "risk_level",
        ),
    )

    prediction_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    medicine_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("medicines.medicine_id", ondelete="CASCADE"), nullable=False, index=True
    )
    prediction_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    horizon_days: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    shortage_probability: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_label: Mapped[bool] = mapped_column(Boolean, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(20), nullable=False)
    stock_coverage_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    expected_lead_time_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    estimated_stockout_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    forecasted_demand: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_name: Mapped[str] = mapped_column(String(80), nullable=False)
    model_version: Mapped[str] = mapped_column(String(40), nullable=False)
    is_simulation: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    top_factors_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    medicine: Mapped[Medicine] = relationship(back_populates="shortage_predictions")
