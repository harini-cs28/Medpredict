"""Strict integrity and accounting validator for synthetic pharmacy CSV datasets."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "ml" / "data" / "generated"

REQUIRED_COLUMNS: dict[str, list[str]] = {
    "medicines": [
        "medicine_id",
        "medicine_name",
        "generic_name",
        "category",
        "primary_supplier_id",
        "base_daily_demand",
        "reorder_point",
        "target_stock_level",
        "min_order_quantity",
    ],
    "suppliers": [
        "supplier_id",
        "supplier_name",
        "expected_lead_time_days",
        "delay_probability",
        "mean_delay_days",
        "partial_delivery_probability",
        "reliability_score",
    ],
    "demand_history": [
        "medicine_id",
        "pharmacy_id",
        "record_date",
        "requested_quantity",
        "dispensed_quantity",
        "unmet_demand",
        "is_surge_day",
    ],
    "inventory_history": [
        "medicine_id",
        "pharmacy_id",
        "record_date",
        "opening_stock",
        "received_quantity",
        "dispensed_quantity",
        "damaged_quantity",
        "closing_stock",
        "reserved_stock",
        "available_stock",
    ],
    "purchase_orders": [
        "po_id",
        "pharmacy_id",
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
    "stockout_events": [
        "event_id",
        "medicine_id",
        "pharmacy_id",
        "event_date",
        "stockout_type",
        "closing_stock",
        "available_stock",
        "requested_quantity",
        "dispensed_quantity",
        "unmet_demand",
        "duration_days",
        "trigger_cause",
    ],
}


@dataclass
class ValidationReport:
    passed: bool
    checks_passed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stats: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "checks_passed_count": len(self.checks_passed),
            "checks_passed": self.checks_passed,
            "errors": self.errors,
            "stats": self.stats,
        }


def validate_data_dir(
    data_dir: Path = DEFAULT_DATA_DIR,
    expected_medicines: int | None = None,
    expected_suppliers: int | None = None,
    expected_days: int | None = None,
) -> ValidationReport:
    """Validate all 6 CSV datasets for schema, integrity, and exact inventory math."""
    data_dir = Path(data_dir)
    checks: list[str] = []
    errors: list[str] = []
    stats: dict[str, object] = {}

    dfs: dict[str, pd.DataFrame] = {}
    for name in REQUIRED_COLUMNS:
        path = data_dir / f"{name}.csv"
        if not path.exists():
            errors.append(f"Missing required CSV file: {path}")
            continue
        df = pd.read_csv(path)
        missing_cols = [c for c in REQUIRED_COLUMNS[name] if c not in df.columns]
        if missing_cols:
            errors.append(f"{name}.csv missing columns: {missing_cols}")
        dfs[name] = df

    if errors:
        return ValidationReport(passed=False, checks_passed=checks, errors=errors, stats=stats)
    checks.append("All 6 CSV files exist with required columns")

    meds = dfs["medicines"]
    sups = dfs["suppliers"]
    dem = dfs["demand_history"]
    inv = dfs["inventory_history"]
    pos = dfs["purchase_orders"]
    so = dfs["stockout_events"]

    # Optional expected count checks
    if expected_medicines is not None and len(meds) != expected_medicines:
        errors.append(f"Expected {expected_medicines} medicines, got {len(meds)}")
    if expected_suppliers is not None and len(sups) != expected_suppliers:
        errors.append(f"Expected {expected_suppliers} suppliers, got {len(sups)}")
    if expected_days is not None:
        days_per_med = dem.groupby("medicine_id")["record_date"].nunique()
        if not (days_per_med == expected_days).all():
            errors.append(f"Not all medicines have exactly {expected_days} demand days")
        inv_days_per_med = inv.groupby("medicine_id")["record_date"].nunique()
        if not (inv_days_per_med == expected_days).all():
            errors.append(f"Not all medicines have exactly {expected_days} inventory days")

    # Primary key uniqueness
    if meds["medicine_id"].is_unique and sups["supplier_id"].is_unique and pos["po_id"].is_unique:
        checks.append("Primary keys unique for medicines, suppliers, purchase_orders")
    else:
        errors.append("Duplicate primary key detected in medicines, suppliers, or purchase_orders")

    if len(so) == 0 or so["event_id"].is_unique:
        checks.append("Primary keys unique for stockout_events")
    else:
        errors.append("Duplicate event_id in stockout_events")

    if not dem.duplicated(subset=["medicine_id", "record_date"]).any() and not inv.duplicated(
        subset=["medicine_id", "record_date"]
    ).any():
        checks.append("No duplicate (medicine_id, record_date) pairs in demand or inventory")
    else:
        errors.append("Duplicate (medicine_id, record_date) detected")

    # Referential integrity
    med_ids = set(meds["medicine_id"])
    sup_ids = set(sups["supplier_id"])
    if not set(meds["primary_supplier_id"]).issubset(sup_ids):
        errors.append("medicines.primary_supplier_id contains unknown supplier_id")
    if not set(dem["medicine_id"]).issubset(med_ids):
        errors.append("demand_history contains unknown medicine_id")
    if not set(inv["medicine_id"]).issubset(med_ids):
        errors.append("inventory_history contains unknown medicine_id")
    if not set(pos["medicine_id"]).issubset(med_ids) or not set(pos["supplier_id"]).issubset(sup_ids):
        errors.append("purchase_orders contains unknown medicine_id or supplier_id")
    if len(so) and not set(so["medicine_id"]).issubset(med_ids):
        errors.append("stockout_events contains unknown medicine_id")
    if not any("unknown" in e for e in errors):
        checks.append("Referential integrity verified across all 6 tables")

    # Date continuity per medicine
    dem_dates = pd.to_datetime(dem["record_date"])
    expected_range = pd.date_range(dem_dates.min(), dem_dates.max(), freq="D")
    bad_continuity = []
    for mid, grp in inv.groupby("medicine_id"):
        g_dates = pd.to_datetime(grp["record_date"]).sort_values()
        if len(g_dates) != len(expected_range) or not (g_dates.values == expected_range.values).all():
            bad_continuity.append(mid)
    if bad_continuity:
        errors.append(f"Date continuity broken for medicines: {bad_continuity[:5]}")
    else:
        checks.append(f"Contiguous daily date coverage verified ({len(expected_range)} days/medicine)")

    # Non-negativity checks
    inv_nonneg_cols = [
        "opening_stock",
        "received_quantity",
        "dispensed_quantity",
        "damaged_quantity",
        "closing_stock",
        "reserved_stock",
        "available_stock",
    ]
    if (inv[inv_nonneg_cols] < 0).any().any():
        errors.append("Negative quantity or stock balance detected in inventory_history")
    elif (dem[["requested_quantity", "dispensed_quantity", "unmet_demand"]] < 0).any().any():
        errors.append("Negative demand quantity detected in demand_history")
    else:
        checks.append("All stock and demand quantities are non-negative")

    # Exact inventory formula check
    expected_closing = (
        inv["opening_stock"]
        + inv["received_quantity"]
        - inv["dispensed_quantity"]
        - inv["damaged_quantity"]
    )
    closing_mismatch = int((inv["closing_stock"] != expected_closing).sum())
    expected_available = inv["closing_stock"] - inv["reserved_stock"]
    available_mismatch = int((inv["available_stock"] != expected_available).sum())
    if closing_mismatch == 0 and available_mismatch == 0:
        checks.append("Inventory balance equations hold identically on 100% of rows")
    else:
        errors.append(
            f"Inventory formula mismatches: closing={closing_mismatch}, available={available_mismatch}"
        )

    # Opening(t) == Closing(t-1)
    inv_sorted = inv.sort_values(["medicine_id", "record_date"]).reset_index(drop=True)
    prev_closing = inv_sorted.groupby("medicine_id")["closing_stock"].shift(1)
    rollover_mismatch = int((prev_closing.notna() & (inv_sorted["opening_stock"] != prev_closing)).sum())
    if rollover_mismatch == 0:
        checks.append("Day-to-day stock rollover (opening[t] == closing[t-1]) holds on 100% of rows")
    else:
        errors.append(f"Stock rollover mismatches: {rollover_mismatch}")

    # Cross-table demand vs inventory reconciliation
    merged = dem.merge(
        inv[["medicine_id", "record_date", "dispensed_quantity"]],
        on=["medicine_id", "record_date"],
        suffixes=("_dem", "_inv"),
    )
    if len(merged) != len(dem) or (merged["dispensed_quantity_dem"] != merged["dispensed_quantity_inv"]).any():
        errors.append("dispensed_quantity mismatch between demand_history and inventory_history")
    elif (dem["unmet_demand"] != (dem["requested_quantity"] - dem["dispensed_quantity"])).any():
        errors.append("unmet_demand != requested_quantity - dispensed_quantity")
    else:
        checks.append("Demand and inventory dispensed/unmet quantities reconcile exactly")

    # Purchase order receipts vs inventory received_quantity
    delivered = pos[pos["status"].isin(["delivered", "partial"])].copy()
    po_receipts = (
        delivered.groupby(["medicine_id", "actual_delivery_date"], as_index=False)["received_quantity"]
        .sum()
        .rename(columns={"actual_delivery_date": "record_date", "received_quantity": "po_received"})
    )
    inv_nonzero = inv[inv["received_quantity"] > 0][["medicine_id", "record_date", "received_quantity"]]
    rec_check = po_receipts.merge(inv_nonzero, on=["medicine_id", "record_date"], how="outer").fillna(0)
    if (rec_check["po_received"] != rec_check["received_quantity"]).any():
        errors.append("Purchase order receipts do not match inventory received_quantity")
    else:
        checks.append("Delivered purchase orders reconcile exactly with inventory receipts")

    # Pending PO anti-leakage check
    pending = pos[pos["status"] == "pending"]
    if len(pending):
        if pending["actual_delivery_date"].notna().any() or (pending["received_quantity"] != 0).any():
            errors.append("Pending POs must not contain actual_delivery_date or nonzero received_quantity")
        elif pending["delay_days"].notna().any() or pending["is_delayed"].notna().any():
            errors.append("Pending POs leak future delay_days/is_delayed outcome")
        else:
            checks.append("Pending purchase orders contain no leaked future delivery outcomes")

    # Stockout events 1-to-1 bijection with unmet_demand > 0
    dem_so_keys = set(
        zip(
            dem.loc[dem["unmet_demand"] > 0, "medicine_id"],
            dem.loc[dem["unmet_demand"] > 0, "record_date"],
        )
    )
    ev_keys = set(zip(so["medicine_id"], so["event_date"])) if len(so) else set()
    if dem_so_keys == ev_keys and len(ev_keys) == len(so):
        checks.append("Stockout events match unmet_demand > 0 days 1-to-1")
    else:
        errors.append(
            f"Stockout event mismatch: demand_unmet_days={len(dem_so_keys)}, event_rows={len(so)}, unique_events={len(ev_keys)}"
        )

    stats = {
        "medicines": int(len(meds)),
        "suppliers": int(len(sups)),
        "days": int(len(expected_range)),
        "demand_rows": int(len(dem)),
        "inventory_rows": int(len(inv)),
        "purchase_orders": int(len(pos)),
        "pending_pos": int(len(pending)),
        "stockout_events": int(len(so)),
        "stockout_day_rate": round(len(so) / max(1, len(dem)), 4),
        "medicines_with_stockouts": int(so["medicine_id"].nunique()) if len(so) else 0,
        "zero_demand_days": int((dem["requested_quantity"] == 0).sum()),
        "delayed_po_rate": round(float(delivered["is_delayed"].astype(bool).mean()), 4) if len(delivered) else 0.0,
        "partial_po_rate": round(float(delivered["is_partial"].astype(bool).mean()), 4) if len(delivered) else 0.0,
        "closing_stock_min": int(inv["closing_stock"].min()),
        "available_stock_min": int(inv["available_stock"].min()),
    }

    return ValidationReport(passed=len(errors) == 0, checks_passed=checks, errors=errors, stats=stats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate generated MedPredict AI synthetic datasets.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--expected-medicines", type=int, default=50)
    parser.add_argument("--expected-suppliers", type=int, default=10)
    parser.add_argument("--expected-days", type=int, default=730)
    args = parser.parse_args()

    report = validate_data_dir(
        data_dir=args.data_dir,
        expected_medicines=args.expected_medicines,
        expected_suppliers=args.expected_suppliers,
        expected_days=args.expected_days,
    )
    print(json.dumps(report.to_dict(), indent=2))
    if not report.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
