"""Initial MedPredict AI schema with all 7 core tables and constraints.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-29
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. suppliers
    op.create_table(
        "suppliers",
        sa.Column("supplier_id", sa.String(length=20), nullable=False),
        sa.Column("supplier_name", sa.String(length=150), nullable=False),
        sa.Column("region", sa.String(length=100), nullable=False),
        sa.Column("expected_lead_time_days", sa.Integer(), nullable=False),
        sa.Column("delay_probability", sa.Float(), nullable=False),
        sa.Column("mean_delay_days", sa.Float(), nullable=False),
        sa.Column("max_delay_days", sa.Integer(), nullable=False),
        sa.Column("partial_delivery_probability", sa.Float(), nullable=False),
        sa.Column("min_fill_rate", sa.Float(), nullable=False),
        sa.Column("reliability_score", sa.Float(), nullable=False),
        sa.Column("contact_email", sa.String(length=200), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("expected_lead_time_days >= 1", name="ck_suppliers_lead_time_positive"),
        sa.CheckConstraint("delay_probability >= 0 AND delay_probability <= 1", name="ck_suppliers_delay_prob_range"),
        sa.CheckConstraint("mean_delay_days >= 0", name="ck_suppliers_mean_delay_nonneg"),
        sa.CheckConstraint("max_delay_days >= 0", name="ck_suppliers_max_delay_nonneg"),
        sa.CheckConstraint(
            "partial_delivery_probability >= 0 AND partial_delivery_probability <= 1",
            name="ck_suppliers_partial_prob_range",
        ),
        sa.CheckConstraint("min_fill_rate > 0 AND min_fill_rate <= 1", name="ck_suppliers_min_fill_rate_range"),
        sa.CheckConstraint(
            "reliability_score >= 0 AND reliability_score <= 100",
            name="ck_suppliers_reliability_range",
        ),
        sa.PrimaryKeyConstraint("supplier_id", name="pk_suppliers"),
        sa.UniqueConstraint("supplier_name", name="uq_suppliers_supplier_name"),
    )

    # 2. medicines
    op.create_table(
        "medicines",
        sa.Column("medicine_id", sa.String(length=20), nullable=False),
        sa.Column("medicine_name", sa.String(length=150), nullable=False),
        sa.Column("generic_name", sa.String(length=150), nullable=False),
        sa.Column("category", sa.String(length=80), nullable=False),
        sa.Column("dosage_form", sa.String(length=60), nullable=False),
        sa.Column("unit_of_measure", sa.String(length=40), nullable=False),
        sa.Column("unit_cost", sa.Numeric(precision=10, scale=2), nullable=False),
        sa.Column("is_critical", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("shelf_life_days", sa.Integer(), nullable=False),
        sa.Column("primary_supplier_id", sa.String(length=20), nullable=False),
        sa.Column("base_daily_demand", sa.Float(), nullable=False),
        sa.Column("demand_pattern", sa.String(length=40), nullable=False),
        sa.Column("reorder_point", sa.Integer(), nullable=False),
        sa.Column("target_stock_level", sa.Integer(), nullable=False),
        sa.Column("min_order_quantity", sa.Integer(), nullable=False),
        sa.Column("safety_stock_days", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("unit_cost >= 0", name="ck_medicines_unit_cost_nonneg"),
        sa.CheckConstraint("shelf_life_days > 0", name="ck_medicines_shelf_life_positive"),
        sa.CheckConstraint("base_daily_demand >= 0", name="ck_medicines_base_demand_nonneg"),
        sa.CheckConstraint("reorder_point >= 0", name="ck_medicines_reorder_point_nonneg"),
        sa.CheckConstraint("target_stock_level >= reorder_point", name="ck_medicines_target_gte_reorder"),
        sa.CheckConstraint("min_order_quantity > 0", name="ck_medicines_moq_positive"),
        sa.CheckConstraint("safety_stock_days >= 0", name="ck_medicines_safety_days_nonneg"),
        sa.ForeignKeyConstraint(
            ["primary_supplier_id"],
            ["suppliers.supplier_id"],
            name="fk_medicines_primary_supplier_id_suppliers",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("medicine_id", name="pk_medicines"),
        sa.UniqueConstraint("medicine_name", name="uq_medicines_medicine_name"),
    )
    op.create_index("ix_medicines_category", "medicines", ["category"], unique=False)
    op.create_index("ix_medicines_is_critical", "medicines", ["is_critical"], unique=False)
    op.create_index("ix_medicines_primary_supplier_id", "medicines", ["primary_supplier_id"], unique=False)

    # 3. demand_history
    op.create_table(
        "demand_history",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("medicine_id", sa.String(length=20), nullable=False),
        sa.Column("pharmacy_id", sa.String(length=30), nullable=False, server_default="PHARM-001"),
        sa.Column("record_date", sa.Date(), nullable=False),
        sa.Column("requested_quantity", sa.Integer(), nullable=False),
        sa.Column("dispensed_quantity", sa.Integer(), nullable=False),
        sa.Column("unmet_demand", sa.Integer(), nullable=False),
        sa.Column("is_surge_day", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("day_of_week", sa.SmallInteger(), nullable=False),
        sa.Column("month", sa.SmallInteger(), nullable=False),
        sa.CheckConstraint("requested_quantity >= 0", name="ck_demand_history_requested_nonneg"),
        sa.CheckConstraint("dispensed_quantity >= 0", name="ck_demand_history_dispensed_nonneg"),
        sa.CheckConstraint("unmet_demand >= 0", name="ck_demand_history_unmet_nonneg"),
        sa.CheckConstraint("dispensed_quantity <= requested_quantity", name="ck_demand_history_dispensed_lte_requested"),
        sa.CheckConstraint("unmet_demand = requested_quantity - dispensed_quantity", name="ck_demand_history_unmet_balance"),
        sa.CheckConstraint("day_of_week >= 0 AND day_of_week <= 6", name="ck_demand_history_weekday_range"),
        sa.CheckConstraint("month >= 1 AND month <= 12", name="ck_demand_history_month_range"),
        sa.ForeignKeyConstraint(
            ["medicine_id"],
            ["medicines.medicine_id"],
            name="fk_demand_history_medicine_id_medicines",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_demand_history"),
        sa.UniqueConstraint(
            "medicine_id", "pharmacy_id", "record_date", name="uq_demand_history_med_pharm_date"
        ),
    )
    op.create_index("ix_demand_history_record_date", "demand_history", ["record_date"], unique=False)
    op.create_index("ix_demand_history_med_date", "demand_history", ["medicine_id", "record_date"], unique=False)

    # 4. inventory_history
    op.create_table(
        "inventory_history",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("medicine_id", sa.String(length=20), nullable=False),
        sa.Column("pharmacy_id", sa.String(length=30), nullable=False, server_default="PHARM-001"),
        sa.Column("record_date", sa.Date(), nullable=False),
        sa.Column("opening_stock", sa.Integer(), nullable=False),
        sa.Column("received_quantity", sa.Integer(), nullable=False),
        sa.Column("dispensed_quantity", sa.Integer(), nullable=False),
        sa.Column("damaged_quantity", sa.Integer(), nullable=False),
        sa.Column("closing_stock", sa.Integer(), nullable=False),
        sa.Column("reserved_stock", sa.Integer(), nullable=False),
        sa.Column("available_stock", sa.Integer(), nullable=False),
        sa.Column("in_transit_quantity", sa.Integer(), nullable=False, server_default="0"),
        sa.CheckConstraint("opening_stock >= 0", name="ck_inventory_history_opening_nonneg"),
        sa.CheckConstraint("received_quantity >= 0", name="ck_inventory_history_received_nonneg"),
        sa.CheckConstraint("dispensed_quantity >= 0", name="ck_inventory_history_dispensed_nonneg"),
        sa.CheckConstraint("damaged_quantity >= 0", name="ck_inventory_history_damaged_nonneg"),
        sa.CheckConstraint("closing_stock >= 0", name="ck_inventory_history_closing_nonneg"),
        sa.CheckConstraint("reserved_stock >= 0", name="ck_inventory_history_reserved_nonneg"),
        sa.CheckConstraint("available_stock >= 0", name="ck_inventory_history_available_nonneg"),
        sa.CheckConstraint("in_transit_quantity >= 0", name="ck_inventory_history_in_transit_nonneg"),
        sa.CheckConstraint(
            "closing_stock = opening_stock + received_quantity - dispensed_quantity - damaged_quantity",
            name="ck_inventory_history_closing_balance",
        ),
        sa.CheckConstraint(
            "available_stock = closing_stock - reserved_stock",
            name="ck_inventory_history_available_balance",
        ),
        sa.ForeignKeyConstraint(
            ["medicine_id"],
            ["medicines.medicine_id"],
            name="fk_inventory_history_medicine_id_medicines",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_inventory_history"),
        sa.UniqueConstraint(
            "medicine_id", "pharmacy_id", "record_date", name="uq_inventory_history_med_pharm_date"
        ),
    )
    op.create_index("ix_inventory_history_record_date", "inventory_history", ["record_date"], unique=False)
    op.create_index("ix_inventory_history_med_date", "inventory_history", ["medicine_id", "record_date"], unique=False)

    # 5. purchase_orders
    op.create_table(
        "purchase_orders",
        sa.Column("po_id", sa.String(length=30), nullable=False),
        sa.Column("pharmacy_id", sa.String(length=30), nullable=False, server_default="PHARM-001"),
        sa.Column("supplier_id", sa.String(length=20), nullable=False),
        sa.Column("medicine_id", sa.String(length=20), nullable=False),
        sa.Column("order_date", sa.Date(), nullable=False),
        sa.Column("expected_lead_time_days", sa.Integer(), nullable=False),
        sa.Column("expected_delivery_date", sa.Date(), nullable=False),
        sa.Column("actual_delivery_date", sa.Date(), nullable=True),
        sa.Column("ordered_quantity", sa.Integer(), nullable=False),
        sa.Column("received_quantity", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("delay_days", sa.Integer(), nullable=True),
        sa.Column("is_delayed", sa.Boolean(), nullable=True),
        sa.Column("is_partial", sa.Boolean(), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.CheckConstraint("expected_lead_time_days >= 0", name="ck_purchase_orders_expected_lt_nonneg"),
        sa.CheckConstraint("ordered_quantity > 0", name="ck_purchase_orders_ordered_qty_positive"),
        sa.CheckConstraint("received_quantity >= 0", name="ck_purchase_orders_received_qty_nonneg"),
        sa.CheckConstraint("received_quantity <= ordered_quantity", name="ck_purchase_orders_received_lte_ordered"),
        sa.CheckConstraint("delay_days IS NULL OR delay_days >= 0", name="ck_purchase_orders_delay_days_nonneg"),
        sa.CheckConstraint("expected_delivery_date >= order_date", name="ck_purchase_orders_expected_date_gte_order"),
        sa.CheckConstraint(
            "actual_delivery_date IS NULL OR actual_delivery_date >= order_date",
            name="ck_purchase_orders_actual_date_gte_order",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'delivered', 'partial', 'cancelled')",
            name="ck_purchase_orders_valid_status",
        ),
        sa.CheckConstraint(
            "status != 'pending' OR (actual_delivery_date IS NULL AND received_quantity = 0 "
            "AND delay_days IS NULL AND is_delayed IS NULL AND is_partial IS NULL)",
            name="ck_purchase_orders_pending_no_delivery_outcome",
        ),
        sa.ForeignKeyConstraint(
            ["medicine_id"],
            ["medicines.medicine_id"],
            name="fk_purchase_orders_medicine_id_medicines",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["supplier_id"],
            ["suppliers.supplier_id"],
            name="fk_purchase_orders_supplier_id_suppliers",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("po_id", name="pk_purchase_orders"),
    )
    op.create_index("ix_purchase_orders_supplier_id", "purchase_orders", ["supplier_id"], unique=False)
    op.create_index("ix_purchase_orders_medicine_id", "purchase_orders", ["medicine_id"], unique=False)
    op.create_index("ix_purchase_orders_order_date", "purchase_orders", ["order_date"], unique=False)
    op.create_index("ix_purchase_orders_status", "purchase_orders", ["status"], unique=False)
    op.create_index("ix_purchase_orders_med_order_date", "purchase_orders", ["medicine_id", "order_date"], unique=False)
    op.create_index(
        "ix_purchase_orders_sup_delivery_date",
        "purchase_orders",
        ["supplier_id", "actual_delivery_date"],
        unique=False,
    )

    # 6. stockout_events
    op.create_table(
        "stockout_events",
        sa.Column("event_id", sa.String(length=30), nullable=False),
        sa.Column("medicine_id", sa.String(length=20), nullable=False),
        sa.Column("pharmacy_id", sa.String(length=30), nullable=False, server_default="PHARM-001"),
        sa.Column("event_date", sa.Date(), nullable=False),
        sa.Column("stockout_type", sa.String(length=30), nullable=False),
        sa.Column("closing_stock", sa.Integer(), nullable=False),
        sa.Column("available_stock", sa.Integer(), nullable=False),
        sa.Column("requested_quantity", sa.Integer(), nullable=False),
        sa.Column("dispensed_quantity", sa.Integer(), nullable=False),
        sa.Column("unmet_demand", sa.Integer(), nullable=False),
        sa.Column("duration_days", sa.Integer(), nullable=False),
        sa.Column("trigger_cause", sa.String(length=50), nullable=False),
        sa.CheckConstraint(
            "stockout_type IN ('full_stockout', 'partial_stockout')",
            name="ck_stockout_events_valid_stockout_type",
        ),
        sa.CheckConstraint("closing_stock >= 0", name="ck_stockout_events_closing_nonneg"),
        sa.CheckConstraint("available_stock >= 0", name="ck_stockout_events_available_nonneg"),
        sa.CheckConstraint("requested_quantity >= 0", name="ck_stockout_events_requested_nonneg"),
        sa.CheckConstraint("dispensed_quantity >= 0", name="ck_stockout_events_dispensed_nonneg"),
        sa.CheckConstraint("unmet_demand > 0", name="ck_stockout_events_unmet_positive"),
        sa.CheckConstraint("unmet_demand = requested_quantity - dispensed_quantity", name="ck_stockout_events_unmet_balance"),
        sa.CheckConstraint("duration_days >= 1", name="ck_stockout_events_duration_positive"),
        sa.ForeignKeyConstraint(
            ["medicine_id"],
            ["medicines.medicine_id"],
            name="fk_stockout_events_medicine_id_medicines",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("event_id", name="pk_stockout_events"),
        sa.UniqueConstraint(
            "medicine_id", "pharmacy_id", "event_date", name="uq_stockout_events_med_pharm_date"
        ),
    )
    op.create_index("ix_stockout_events_medicine_id", "stockout_events", ["medicine_id"], unique=False)
    op.create_index("ix_stockout_events_event_date", "stockout_events", ["event_date"], unique=False)
    op.create_index("ix_stockout_events_trigger_cause", "stockout_events", ["trigger_cause"], unique=False)
    op.create_index("ix_stockout_events_med_date", "stockout_events", ["medicine_id", "event_date"], unique=False)

    # 7. shortage_predictions
    op.create_table(
        "shortage_predictions",
        sa.Column("prediction_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("medicine_id", sa.String(length=20), nullable=False),
        sa.Column("prediction_date", sa.Date(), nullable=False),
        sa.Column("horizon_days", sa.SmallInteger(), nullable=False),
        sa.Column("shortage_probability", sa.Float(), nullable=False),
        sa.Column("predicted_label", sa.Boolean(), nullable=False),
        sa.Column("risk_level", sa.String(length=20), nullable=False),
        sa.Column("stock_coverage_days", sa.Float(), nullable=True),
        sa.Column("expected_lead_time_days", sa.Float(), nullable=True),
        sa.Column("estimated_stockout_date", sa.Date(), nullable=True),
        sa.Column("forecasted_demand", sa.Float(), nullable=True),
        sa.Column("model_name", sa.String(length=80), nullable=False),
        sa.Column("model_version", sa.String(length=40), nullable=False),
        sa.Column("is_simulation", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("top_factors_json", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("horizon_days IN (7, 14, 30)", name="ck_shortage_predictions_valid_horizon"),
        sa.CheckConstraint(
            "shortage_probability >= 0 AND shortage_probability <= 1",
            name="ck_shortage_predictions_probability_range",
        ),
        sa.CheckConstraint(
            "risk_level IN ('Low', 'Medium', 'High', 'Critical')",
            name="ck_shortage_predictions_valid_risk_level",
        ),
        sa.CheckConstraint(
            "stock_coverage_days IS NULL OR stock_coverage_days >= 0",
            name="ck_shortage_predictions_coverage_nonneg",
        ),
        sa.CheckConstraint(
            "expected_lead_time_days IS NULL OR expected_lead_time_days >= 0",
            name="ck_shortage_predictions_lead_time_nonneg",
        ),
        sa.CheckConstraint(
            "forecasted_demand IS NULL OR forecasted_demand >= 0",
            name="ck_shortage_predictions_forecast_nonneg",
        ),
        sa.ForeignKeyConstraint(
            ["medicine_id"],
            ["medicines.medicine_id"],
            name="fk_shortage_predictions_medicine_id_medicines",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("prediction_id", name="pk_shortage_predictions"),
        sa.UniqueConstraint(
            "medicine_id",
            "prediction_date",
            "horizon_days",
            "model_name",
            "model_version",
            "is_simulation",
            name="uq_shortage_predictions_key",
        ),
    )
    op.create_index("ix_shortage_predictions_medicine_id", "shortage_predictions", ["medicine_id"], unique=False)
    op.create_index("ix_shortage_predictions_prediction_date", "shortage_predictions", ["prediction_date"], unique=False)
    op.create_index(
        "ix_shortage_predictions_date_horizon_risk",
        "shortage_predictions",
        ["prediction_date", "horizon_days", "risk_level"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("shortage_predictions")
    op.drop_table("stockout_events")
    op.drop_table("purchase_orders")
    op.drop_table("inventory_history")
    op.drop_table("demand_history")
    op.drop_table("medicines")
    op.drop_table("suppliers")
