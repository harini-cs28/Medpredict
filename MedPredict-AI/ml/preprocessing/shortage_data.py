"""Read-only PostgreSQL extraction of all 6 tables needed for shortage prediction."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models import (
    DemandHistory,
    InventoryHistory,
    Medicine,
    PurchaseOrder,
    StockoutEvent,
    Supplier,
)


def load_shortage_dataset_from_db(
    session: Session,
    *,
    as_of_date: Any | None = None,
    medicine_id: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load medicines, suppliers, demand, inventory, POs, and stockouts (read-only).

    When ``as_of_date`` is provided, time-indexed records are filtered to
    ``<= as_of_date`` to support strictly causal inference snapshots.
    """
    med_stmt = select(
        Medicine.medicine_id,
        Medicine.medicine_name,
        Medicine.category,
        Medicine.is_critical,
        Medicine.primary_supplier_id,
        Medicine.reorder_point,
        Medicine.target_stock_level,
        Medicine.safety_stock_days,
    ).order_by(Medicine.medicine_id.asc())
    if medicine_id is not None:
        med_stmt = med_stmt.where(Medicine.medicine_id == medicine_id)
    medicines = pd.DataFrame(
        session.execute(med_stmt).all(),
        columns=[
            "medicine_id",
            "medicine_name",
            "category",
            "is_critical",
            "primary_supplier_id",
            "reorder_point",
            "target_stock_level",
            "safety_stock_days",
        ],
    )

    sup_stmt = select(
        Supplier.supplier_id,
        Supplier.supplier_name,
        Supplier.expected_lead_time_days,
        Supplier.reliability_score,
        Supplier.is_active,
    ).order_by(Supplier.supplier_id.asc())
    suppliers = pd.DataFrame(
        session.execute(sup_stmt).all(),
        columns=[
            "supplier_id",
            "supplier_name",
            "expected_lead_time_days",
            "reliability_score",
            "is_active",
        ],
    )

    dem_stmt = select(
        DemandHistory.medicine_id,
        DemandHistory.record_date,
        DemandHistory.requested_quantity,
        DemandHistory.dispensed_quantity,
        DemandHistory.unmet_demand,
    ).order_by(DemandHistory.medicine_id.asc(), DemandHistory.record_date.asc())
    if medicine_id is not None:
        dem_stmt = dem_stmt.where(DemandHistory.medicine_id == medicine_id)
    if as_of_date is not None:
        dem_stmt = dem_stmt.where(DemandHistory.record_date <= as_of_date)
    demand_history = pd.DataFrame(
        session.execute(dem_stmt).all(),
        columns=[
            "medicine_id",
            "record_date",
            "requested_quantity",
            "dispensed_quantity",
            "unmet_demand",
        ],
    )

    inv_stmt = select(
        InventoryHistory.medicine_id,
        InventoryHistory.record_date,
        InventoryHistory.opening_stock,
        InventoryHistory.received_quantity,
        InventoryHistory.dispensed_quantity,
        InventoryHistory.damaged_quantity,
        InventoryHistory.closing_stock,
        InventoryHistory.reserved_stock,
        InventoryHistory.available_stock,
    ).order_by(InventoryHistory.medicine_id.asc(), InventoryHistory.record_date.asc())
    if medicine_id is not None:
        inv_stmt = inv_stmt.where(InventoryHistory.medicine_id == medicine_id)
    if as_of_date is not None:
        inv_stmt = inv_stmt.where(InventoryHistory.record_date <= as_of_date)
    inventory_history = pd.DataFrame(
        session.execute(inv_stmt).all(),
        columns=[
            "medicine_id",
            "record_date",
            "opening_stock",
            "received_quantity",
            "dispensed_quantity",
            "damaged_quantity",
            "closing_stock",
            "reserved_stock",
            "available_stock",
        ],
    )

    po_stmt = select(
        PurchaseOrder.po_id,
        PurchaseOrder.supplier_id,
        PurchaseOrder.medicine_id,
        PurchaseOrder.order_date,
        PurchaseOrder.expected_lead_time_days,
        PurchaseOrder.expected_delivery_date,
        PurchaseOrder.actual_delivery_date,
        PurchaseOrder.ordered_quantity,
        PurchaseOrder.received_quantity,
        PurchaseOrder.delay_days,
        PurchaseOrder.is_delayed,
        PurchaseOrder.is_partial,
        PurchaseOrder.status,
    ).order_by(PurchaseOrder.order_date.asc(), PurchaseOrder.po_id.asc())
    if as_of_date is not None:
        po_stmt = po_stmt.where(PurchaseOrder.order_date <= as_of_date)
    purchase_orders = pd.DataFrame(
        session.execute(po_stmt).all(),
        columns=[
            "po_id",
            "supplier_id",
            "medicine_id",
            "order_date",
            "expected_lead_time_days",
            "expected_delivery_date",
            "actual_delivery_date",
            "ordered_quantity",
            "received_quantity",
            "delay_days",
            "is_delayed",
            "is_partial",
            "status",
        ],
    )

    so_stmt = select(
        StockoutEvent.event_id,
        StockoutEvent.medicine_id,
        StockoutEvent.event_date,
        StockoutEvent.unmet_demand,
        StockoutEvent.stockout_type,
    ).order_by(StockoutEvent.medicine_id.asc(), StockoutEvent.event_date.asc())
    if medicine_id is not None:
        so_stmt = so_stmt.where(StockoutEvent.medicine_id == medicine_id)
    if as_of_date is not None:
        so_stmt = so_stmt.where(StockoutEvent.event_date <= as_of_date)
    stockout_events = pd.DataFrame(
        session.execute(so_stmt).all(),
        columns=[
            "event_id",
            "medicine_id",
            "event_date",
            "unmet_demand",
            "stockout_type",
        ],
    )

    return {
        "medicines": medicines,
        "suppliers": suppliers,
        "demand_history": demand_history,
        "inventory_history": inventory_history,
        "purchase_orders": purchase_orders,
        "stockout_events": stockout_events,
    }
