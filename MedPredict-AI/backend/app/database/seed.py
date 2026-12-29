"""Transactional, idempotent CSV importer for loading synthetic datasets into PostgreSQL.

Loads the 6 existing generated CSV files in strict foreign-key order:
  1. suppliers
  2. medicines
  3. demand_history
  4. inventory_history
  5. purchase_orders
  6. stockout_events

Uses PostgreSQL INSERT ... ON CONFLICT DO NOTHING inside a single transaction
so re-running is safe (no duplicates) and any error rolls back the entire load.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.database.models import (
    DemandHistory,
    InventoryHistory,
    Medicine,
    PurchaseOrder,
    StockoutEvent,
    Supplier,
)
from backend.app.database.session import get_session_factory

BATCH_SIZE = 2000


def _is_null(val: Any) -> bool:
    if val is None:
        return True
    try:
        return bool(pd.isna(val))
    except Exception:
        return False


def _to_int(val: Any, *, nullable: bool = False) -> int | None:
    if _is_null(val):
        if nullable:
            return None
        raise ValueError(f"Unexpected null integer value: {val!r}")
    return int(round(float(val)))


def _to_float(val: Any, *, nullable: bool = False) -> float | None:
    if _is_null(val):
        if nullable:
            return None
        raise ValueError(f"Unexpected null float value: {val!r}")
    return float(val)


def _to_decimal(val: Any) -> Decimal:
    if _is_null(val):
        raise ValueError(f"Unexpected null decimal value: {val!r}")
    return Decimal(str(round(float(val), 2)))


def _to_bool(val: Any, *, nullable: bool = False) -> bool | None:
    if _is_null(val):
        if nullable:
            return None
        raise ValueError(f"Unexpected null boolean value: {val!r}")
    if isinstance(val, bool):
        return val
    text_val = str(val).strip().lower()
    if text_val in {"true", "1", "yes", "t"}:
        return True
    if text_val in {"false", "0", "no", "f"}:
        return False
    raise ValueError(f"Invalid boolean value: {val!r}")


def _to_date(val: Any, *, nullable: bool = False) -> date | None:
    if _is_null(val):
        if nullable:
            return None
        raise ValueError(f"Unexpected null date value: {val!r}")
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val).strip()[:10])


def _to_str(val: Any, *, nullable: bool = False) -> str | None:
    if _is_null(val):
        if nullable:
            return None
        raise ValueError(f"Unexpected null string value: {val!r}")
    return str(val).strip()


def load_csv_records(table_name: str, csv_path: Path) -> list[dict[str, Any]]:
    """Read a CSV file and normalize all columns to strict Python DB types."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Required CSV file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    records: list[dict[str, Any]] = []

    if table_name == "suppliers":
        for row in df.to_dict(orient="records"):
            records.append(
                {
                    "supplier_id": _to_str(row["supplier_id"]),
                    "supplier_name": _to_str(row["supplier_name"]),
                    "region": _to_str(row["region"]),
                    "expected_lead_time_days": _to_int(row["expected_lead_time_days"]),
                    "delay_probability": _to_float(row["delay_probability"]),
                    "mean_delay_days": _to_float(row["mean_delay_days"]),
                    "max_delay_days": _to_int(row["max_delay_days"]),
                    "partial_delivery_probability": _to_float(row["partial_delivery_probability"]),
                    "min_fill_rate": _to_float(row["min_fill_rate"]),
                    "reliability_score": _to_float(row["reliability_score"]),
                    "contact_email": _to_str(row.get("contact_email"), nullable=True),
                    "is_active": _to_bool(row.get("is_active", True)),
                }
            )
    elif table_name == "medicines":
        for row in df.to_dict(orient="records"):
            records.append(
                {
                    "medicine_id": _to_str(row["medicine_id"]),
                    "medicine_name": _to_str(row["medicine_name"]),
                    "generic_name": _to_str(row["generic_name"]),
                    "category": _to_str(row["category"]),
                    "dosage_form": _to_str(row["dosage_form"]),
                    "unit_of_measure": _to_str(row["unit_of_measure"]),
                    "unit_cost": _to_decimal(row["unit_cost"]),
                    "is_critical": _to_bool(row["is_critical"]),
                    "shelf_life_days": _to_int(row["shelf_life_days"]),
                    "primary_supplier_id": _to_str(row["primary_supplier_id"]),
                    "base_daily_demand": _to_float(row["base_daily_demand"]),
                    "demand_pattern": _to_str(row["demand_pattern"]),
                    "reorder_point": _to_int(row["reorder_point"]),
                    "target_stock_level": _to_int(row["target_stock_level"]),
                    "min_order_quantity": _to_int(row["min_order_quantity"]),
                    "safety_stock_days": _to_float(row["safety_stock_days"]),
                }
            )
    elif table_name == "demand_history":
        for row in df.to_dict(orient="records"):
            records.append(
                {
                    "medicine_id": _to_str(row["medicine_id"]),
                    "pharmacy_id": _to_str(row["pharmacy_id"]),
                    "record_date": _to_date(row["record_date"]),
                    "requested_quantity": _to_int(row["requested_quantity"]),
                    "dispensed_quantity": _to_int(row["dispensed_quantity"]),
                    "unmet_demand": _to_int(row["unmet_demand"]),
                    "is_surge_day": _to_bool(row["is_surge_day"]),
                    "day_of_week": _to_int(row["day_of_week"]),
                    "month": _to_int(row["month"]),
                }
            )
    elif table_name == "inventory_history":
        for row in df.to_dict(orient="records"):
            records.append(
                {
                    "medicine_id": _to_str(row["medicine_id"]),
                    "pharmacy_id": _to_str(row["pharmacy_id"]),
                    "record_date": _to_date(row["record_date"]),
                    "opening_stock": _to_int(row["opening_stock"]),
                    "received_quantity": _to_int(row["received_quantity"]),
                    "dispensed_quantity": _to_int(row["dispensed_quantity"]),
                    "damaged_quantity": _to_int(row["damaged_quantity"]),
                    "closing_stock": _to_int(row["closing_stock"]),
                    "reserved_stock": _to_int(row["reserved_stock"]),
                    "available_stock": _to_int(row["available_stock"]),
                    "in_transit_quantity": _to_int(row.get("in_transit_quantity", 0)),
                }
            )
    elif table_name == "purchase_orders":
        for row in df.to_dict(orient="records"):
            status = _to_str(row["status"])
            records.append(
                {
                    "po_id": _to_str(row["po_id"]),
                    "pharmacy_id": _to_str(row["pharmacy_id"]),
                    "supplier_id": _to_str(row["supplier_id"]),
                    "medicine_id": _to_str(row["medicine_id"]),
                    "order_date": _to_date(row["order_date"]),
                    "expected_lead_time_days": _to_int(row["expected_lead_time_days"]),
                    "expected_delivery_date": _to_date(row["expected_delivery_date"]),
                    "actual_delivery_date": _to_date(row.get("actual_delivery_date"), nullable=True),
                    "ordered_quantity": _to_int(row["ordered_quantity"]),
                    "received_quantity": _to_int(row["received_quantity"]),
                    "delay_days": _to_int(row.get("delay_days"), nullable=True),
                    "is_delayed": _to_bool(row.get("is_delayed"), nullable=True),
                    "is_partial": _to_bool(row.get("is_partial"), nullable=True),
                    "status": status,
                }
            )
    elif table_name == "stockout_events":
        for row in df.to_dict(orient="records"):
            records.append(
                {
                    "event_id": _to_str(row["event_id"]),
                    "medicine_id": _to_str(row["medicine_id"]),
                    "pharmacy_id": _to_str(row["pharmacy_id"]),
                    "event_date": _to_date(row["event_date"]),
                    "stockout_type": _to_str(row["stockout_type"]),
                    "closing_stock": _to_int(row["closing_stock"]),
                    "available_stock": _to_int(row["available_stock"]),
                    "requested_quantity": _to_int(row["requested_quantity"]),
                    "dispensed_quantity": _to_int(row["dispensed_quantity"]),
                    "unmet_demand": _to_int(row["unmet_demand"]),
                    "duration_days": _to_int(row["duration_days"]),
                    "trigger_cause": _to_str(row["trigger_cause"]),
                }
            )
    else:
        raise ValueError(f"Unsupported table name: {table_name}")

    return records


IMPORT_ORDER: list[tuple[str, type[Any], list[str]]] = [
    ("suppliers", Supplier, ["supplier_id"]),
    ("medicines", Medicine, ["medicine_id"]),
    ("demand_history", DemandHistory, ["medicine_id", "pharmacy_id", "record_date"]),
    ("inventory_history", InventoryHistory, ["medicine_id", "pharmacy_id", "record_date"]),
    ("purchase_orders", PurchaseOrder, ["po_id"]),
    ("stockout_events", StockoutEvent, ["event_id"]),
]


def import_synthetic_csvs(
    session: Session,
    data_dir: Path | None = None,
    *,
    commit: bool = True,
    batch_size: int = BATCH_SIZE,
) -> dict[str, dict[str, int]]:
    """Import all 6 CSV datasets into PostgreSQL atomically and idempotently.

    Returns per-table counts: ``source_rows``, ``inserted``, ``skipped_duplicates``, ``total_in_db``.
    Rolls back the transaction on any exception.
    """
    resolved_dir = Path(data_dir) if data_dir is not None else get_settings().resolved_synthetic_data_dir
    report: dict[str, dict[str, int]] = {}

    try:
        for table_name, model, conflict_cols in IMPORT_ORDER:
            records = load_csv_records(table_name, resolved_dir / f"{table_name}.csv")
            before_count = int(session.execute(select(func.count()).select_from(model)).scalar_one())

            for i in range(0, len(records), batch_size):
                chunk = records[i : i + batch_size]
                stmt = (
                    pg_insert(model)
                    .values(chunk)
                    .on_conflict_do_nothing(index_elements=conflict_cols)
                )
                session.execute(stmt)

            after_count = int(session.execute(select(func.count()).select_from(model)).scalar_one())
            inserted = after_count - before_count
            skipped = len(records) - inserted
            report[table_name] = {
                "source_rows": len(records),
                "inserted": inserted,
                "skipped_duplicates": skipped,
                "total_in_db": after_count,
            }

        if commit:
            session.commit()
    except Exception:
        session.rollback()
        raise

    return report


def verify_database_integrity(session: Session) -> dict[str, Any]:
    """Run SQL-level integrity checks over imported PostgreSQL tables."""
    counts = {
        "suppliers": int(session.execute(select(func.count()).select_from(Supplier)).scalar_one()),
        "medicines": int(session.execute(select(func.count()).select_from(Medicine)).scalar_one()),
        "demand_history": int(session.execute(select(func.count()).select_from(DemandHistory)).scalar_one()),
        "inventory_history": int(session.execute(select(func.count()).select_from(InventoryHistory)).scalar_one()),
        "purchase_orders": int(session.execute(select(func.count()).select_from(PurchaseOrder)).scalar_one()),
        "stockout_events": int(session.execute(select(func.count()).select_from(StockoutEvent)).scalar_one()),
    }

    balance_mismatches = int(
        session.execute(
            text(
                """
                SELECT COUNT(*) FROM inventory_history
                WHERE closing_stock <> opening_stock + received_quantity - dispensed_quantity - damaged_quantity
                   OR available_stock <> closing_stock - reserved_stock
                """
            )
        ).scalar_one()
    )

    rollover_mismatches = int(
        session.execute(
            text(
                """
                WITH ordered AS (
                    SELECT medicine_id, pharmacy_id, record_date, opening_stock,
                           LAG(closing_stock) OVER (
                               PARTITION BY medicine_id, pharmacy_id ORDER BY record_date
                           ) AS prev_closing
                    FROM inventory_history
                )
                SELECT COUNT(*) FROM ordered
                WHERE prev_closing IS NOT NULL AND opening_stock <> prev_closing
                """
            )
        ).scalar_one()
    )

    unmet_stockout_mismatches = int(
        session.execute(
            text(
                """
                SELECT (
                    SELECT COUNT(*) FROM demand_history d
                    WHERE d.unmet_demand > 0
                      AND NOT EXISTS (
                          SELECT 1 FROM stockout_events s
                          WHERE s.medicine_id = d.medicine_id
                            AND s.pharmacy_id = d.pharmacy_id
                            AND s.event_date = d.record_date
                      )
                ) + (
                    SELECT COUNT(*) FROM stockout_events s
                    WHERE NOT EXISTS (
                        SELECT 1 FROM demand_history d
                        WHERE d.medicine_id = s.medicine_id
                          AND d.pharmacy_id = s.pharmacy_id
                          AND d.record_date = s.event_date
                          AND d.unmet_demand > 0
                    )
                )
                """
            )
        ).scalar_one()
    )

    return {
        "row_counts": counts,
        "balance_mismatches": balance_mismatches,
        "rollover_mismatches": rollover_mismatches,
        "unmet_stockout_mismatches": unmet_stockout_mismatches,
        "passed": (
            balance_mismatches == 0
            and rollover_mismatches == 0
            and unmet_stockout_mismatches == 0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Import generated synthetic CSVs into PostgreSQL.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional override path to generated CSV directory.",
    )
    args = parser.parse_args()

    try:
        session_factory = get_session_factory()
        with session_factory() as session:
            report = import_synthetic_csvs(session, data_dir=args.data_dir, commit=True)
            verification = verify_database_integrity(session)
    except Exception as exc:
        print(f"ERROR: Database import failed and was rolled back: {type(exc).__name__}", file=sys.stderr)
        print(str(exc).splitlines()[0], file=sys.stderr)
        raise SystemExit(1)

    print(json.dumps({"import_report": report, "verification": verification}, indent=2))
    if not verification["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
