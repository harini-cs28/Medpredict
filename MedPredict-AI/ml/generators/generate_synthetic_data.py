"""Reproducible synthetic pharmacy data generator for MedPredict AI.

Generates 6 linked CSV datasets (+ metadata.json) simulating 1 pharmacy,
50 medicines, 10 suppliers, and 730 daily records with realistic demand
patterns, seasonal peaks, surges, supplier delivery delays, partial deliveries,
actual stock depletion, and independently derived stockout events.

Inventory accounting invariants enforced on every medicine-day:
    Closing Stock   = Opening Stock + Received Quantity - Dispensed Quantity - Damaged Quantity
    Available Stock = Closing Stock - Reserved Stock
    Opening Stock(t) = Closing Stock(t-1)
    Closing Stock >= 0, Available Stock >= 0

SYNTHETIC DATA DISCLAIMER:
All generated records are 100% synthetic and do NOT represent real hospital,
supplier, or pharmacy observations.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ml.generators.catalog import MEDICINES, SUPPLIERS, MedicineSpec, SupplierSpec

DEFAULT_SEED = 42
DEFAULT_DAYS = 730
DEFAULT_START_DATE = date(2024, 1, 1)
PHARMACY_ID = "PHARM-001"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "ml" / "data" / "generated"


@dataclass
class _PendingOrder:
    po_id: str
    supplier_id: str
    medicine_id: str
    order_date: date
    expected_lead_time_days: int
    expected_delivery_date: date
    actual_delivery_date: date
    ordered_quantity: int
    received_quantity_on_arrival: int
    delay_days: int
    is_delayed: bool
    is_partial: bool


def _round_pack(qty: float, pack: int = 10) -> int:
    if qty <= 0:
        return 0
    return int(math.ceil(qty / pack) * pack)


def _generate_supplier_disruption_mask(
    suppliers: list[SupplierSpec],
    num_days: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Create exogenous supplier disruption windows (independent of ML/stock)."""
    masks: dict[str, np.ndarray] = {}
    for sup in suppliers:
        mask = np.zeros(num_days, dtype=bool)
        expected_events = sup.disruption_prob_per_year * (num_days / 365.0)
        n_events = int(rng.poisson(expected_events))
        for _ in range(n_events):
            start = int(rng.integers(10, max(11, num_days - 20)))
            duration = int(rng.integers(12, 32))
            end = min(num_days, start + duration)
            mask[start:end] = True
        masks[sup.supplier_id] = mask
    return masks


def _generate_surge_series(
    med: MedicineSpec,
    num_days: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create multi-day exogenous demand surge multipliers (>= 1.0)."""
    mult = np.ones(num_days, dtype=float)
    day = 0
    while day < num_days:
        if rng.random() < med.surge_probability_daily:
            duration = int(rng.integers(3, 10))
            peak_mult = float(rng.uniform(med.surge_multiplier_min, med.surge_multiplier_max))
            for k in range(duration):
                idx = day + k
                if idx >= num_days:
                    break
                # Smooth triangular surge envelope peaking near the middle
                pos = (k + 0.5) / duration
                envelope = 1.0 - abs(2.0 * pos - 1.0)
                candidate = 1.0 + (peak_mult - 1.0) * (0.45 + 0.55 * envelope)
                if candidate > mult[idx]:
                    mult[idx] = candidate
            day += duration + int(rng.integers(4, 12))
        else:
            day += 1
    return mult


def _compute_daily_demand(
    med: MedicineSpec,
    day_idx: int,
    current_date: date,
    surge_mult: float,
    rng: np.random.Generator,
) -> int:
    """Compute realistic daily requested demand for one medicine on one day."""
    if med.base_daily_demand <= 0:
        return 0

    doy = current_date.timetuple().tm_yday
    # Smooth annual seasonality
    phase = 2.0 * math.pi * (doy - med.seasonality_peak_day) / 365.25
    seasonality = 1.0 + med.seasonality_amplitude * math.cos(phase)

    # Gradual trend over the simulation horizon
    trend = 1.0 + med.trend_annual_pct * (day_idx / 365.0)

    # Weekly pattern: slightly elevated Monday/Tuesday, lower Sat/Sun
    weekday = current_date.weekday()  # 0=Mon .. 6=Sun
    weekday_weights = {
        0: 1.09,
        1: 1.06,
        2: 1.03,
        3: 1.02,
        4: 1.04,
        5: med.weekend_factor,
        6: med.weekend_factor * 0.88,
    }
    w_factor = weekday_weights[weekday]

    mean_demand = max(0.05, med.base_daily_demand * seasonality * trend * w_factor * surge_mult)

    if med.demand_pattern == "slow_mover":
        # Over-dispersed negative-binomial-like draw via Gamma-Poisson mixture; produces real 0-demand days
        shape = max(0.8, 1.0 / max(med.volatility ** 2, 0.05))
        lam = float(rng.gamma(shape=shape, scale=mean_demand / shape))
        return int(rng.poisson(max(0.0, lam)))

    # Gamma-Poisson or rounded Normal with realistic day-to-day volatility
    noise_sd = max(0.5, mean_demand * med.volatility)
    raw = rng.normal(loc=mean_demand, scale=noise_sd)
    return int(max(0, round(raw)))


def _infer_trigger_cause(
    had_delayed_delivery_recently: bool,
    had_partial_delivery_recently: bool,
    has_overdue_open_po: bool,
    is_surge_day: bool,
    recent_surge: bool,
) -> str:
    delay_flag = had_delayed_delivery_recently or has_overdue_open_po
    surge_flag = is_surge_day or recent_surge
    if delay_flag and surge_flag:
        return "combined_delay_and_surge"
    if had_partial_delivery_recently and not delay_flag:
        return "partial_delivery"
    if delay_flag:
        return "supplier_delay"
    if surge_flag:
        return "demand_surge"
    return "inventory_depletion"


def generate_datasets(
    seed: int = DEFAULT_SEED,
    num_days: int = DEFAULT_DAYS,
    start_date: date = DEFAULT_START_DATE,
    medicines: list[MedicineSpec] | None = None,
    suppliers: list[SupplierSpec] | None = None,
    output_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Run the synthetic pharmacy simulation and optionally save CSV files.

    Returns a dictionary mapping dataset name to DataFrame.
    """
    med_list = medicines if medicines is not None else MEDICINES
    sup_list = suppliers if suppliers is not None else SUPPLIERS
    sup_map = {s.supplier_id: s for s in sup_list}

    rng = np.random.default_rng(seed)
    end_date = start_date + timedelta(days=num_days - 1)
    disruption_masks = _generate_supplier_disruption_mask(sup_list, num_days, rng)

    # 1. suppliers.csv
    suppliers_rows = [
        {
            "supplier_id": s.supplier_id,
            "supplier_name": s.supplier_name,
            "region": s.region,
            "expected_lead_time_days": s.expected_lead_time_days,
            "delay_probability": round(s.delay_probability, 4),
            "mean_delay_days": round(s.mean_delay_days, 2),
            "max_delay_days": s.max_delay_days,
            "partial_delivery_probability": round(s.partial_delivery_probability, 4),
            "min_fill_rate": round(s.min_fill_rate, 2),
            "reliability_score": s.reliability_score,
            "contact_email": s.contact_email,
            "is_active": s.is_active,
        }
        for s in sup_list
    ]
    suppliers_df = pd.DataFrame(suppliers_rows)

    # 2. medicines.csv
    medicines_rows = []
    for m in med_list:
        sup = sup_map[m.primary_supplier_id]
        reorder_point = int(
            round(m.base_daily_demand * (sup.expected_lead_time_days + m.safety_stock_days) * m.reorder_buffer_factor)
        )
        target_stock = max(
            reorder_point + m.min_order_quantity,
            int(round(m.base_daily_demand * (sup.expected_lead_time_days + m.target_cover_days))),
        )
        medicines_rows.append(
            {
                "medicine_id": m.medicine_id,
                "medicine_name": m.medicine_name,
                "generic_name": m.generic_name,
                "category": m.category,
                "dosage_form": m.dosage_form,
                "unit_of_measure": m.unit_of_measure,
                "unit_cost": round(m.unit_cost, 2),
                "is_critical": m.is_critical,
                "shelf_life_days": m.shelf_life_days,
                "primary_supplier_id": m.primary_supplier_id,
                "base_daily_demand": round(m.base_daily_demand, 2),
                "demand_pattern": m.demand_pattern,
                "reorder_point": reorder_point,
                "target_stock_level": target_stock,
                "min_order_quantity": m.min_order_quantity,
                "safety_stock_days": round(m.safety_stock_days, 1),
            }
        )
    medicines_df = pd.DataFrame(medicines_rows)

    demand_rows: list[dict] = []
    inventory_rows: list[dict] = []
    po_rows: list[dict] = []
    stockout_rows: list[dict] = []

    po_counter = 1
    stockout_counter = 1

    for med_row, m in zip(medicines_rows, med_list):
        sup = sup_map[m.primary_supplier_id]
        disruption_mask = disruption_masks[sup.supplier_id]
        surge_series = _generate_surge_series(m, num_days, rng)

        reorder_point = med_row["reorder_point"]
        target_stock_level = med_row["target_stock_level"]

        # Start with healthy inventory (~target stock with mild variation)
        opening_stock = int(round(target_stock_level * float(rng.uniform(0.75, 1.05))))
        pending_orders: list[_PendingOrder] = []
        recent_delay_days_left = 0
        recent_partial_days_left = 0
        recent_surge_days_left = 0
        stockout_streak = 0

        for day_idx in range(num_days):
            current_date = start_date + timedelta(days=day_idx)
            surge_mult = float(surge_series[day_idx])
            is_surge_day = surge_mult > 1.25
            if is_surge_day:
                recent_surge_days_left = 7
            elif recent_surge_days_left > 0:
                recent_surge_days_left -= 1

            # --- Step A: Receive purchase orders arriving today ---
            received_today = 0
            still_pending: list[_PendingOrder] = []
            for po in pending_orders:
                if po.actual_delivery_date == current_date:
                    received_today += po.received_quantity_on_arrival
                    if po.is_delayed:
                        recent_delay_days_left = 10
                    if po.is_partial:
                        recent_partial_days_left = 10
                    status = "partial" if po.is_partial else "delivered"
                    po_rows.append(
                        {
                            "po_id": po.po_id,
                            "pharmacy_id": PHARMACY_ID,
                            "supplier_id": po.supplier_id,
                            "medicine_id": po.medicine_id,
                            "order_date": po.order_date.isoformat(),
                            "expected_lead_time_days": po.expected_lead_time_days,
                            "expected_delivery_date": po.expected_delivery_date.isoformat(),
                            "actual_delivery_date": po.actual_delivery_date.isoformat(),
                            "ordered_quantity": po.ordered_quantity,
                            "received_quantity": po.received_quantity_on_arrival,
                            "delay_days": po.delay_days,
                            "is_delayed": po.is_delayed,
                            "is_partial": po.is_partial,
                            "status": status,
                        }
                    )
                else:
                    still_pending.append(po)
            pending_orders = still_pending

            stock_after_receipt = opening_stock + received_today

            # --- Step B: Damaged / expired shrinkage ---
            damaged_qty = (
                int(rng.binomial(stock_after_receipt, m.damage_rate))
                if stock_after_receipt > 0 and m.damage_rate > 0
                else 0
            )
            usable_before_dispense = stock_after_receipt - damaged_qty

            # --- Step C: Reserved stock (held for pending prescriptions/safety ward buffer) ---
            # Keep reserved stock realistic (~0-12% of base demand) and always <= usable_before_dispense
            reserve_frac = float(rng.uniform(0.0, 0.12))
            desired_reserved = int(round(m.base_daily_demand * reserve_frac))
            reserved_stock = min(desired_reserved, usable_before_dispense)
            fulfillable_stock = usable_before_dispense - reserved_stock

            # --- Step D: Realized patient demand & dispensing ---
            requested_qty = _compute_daily_demand(m, day_idx, current_date, surge_mult, rng)
            dispensed_qty = min(requested_qty, fulfillable_stock)
            unmet_demand = requested_qty - dispensed_qty

            # --- Step E: Exact inventory balance equations ---
            closing_stock = opening_stock + received_today - dispensed_qty - damaged_qty
            available_stock = closing_stock - reserved_stock

            assert closing_stock >= 0, f"Negative closing_stock for {m.medicine_id} on {current_date}"
            assert available_stock >= 0, f"Negative available_stock for {m.medicine_id} on {current_date}"
            assert closing_stock == usable_before_dispense - dispensed_qty

            # --- Step F: Record demand & inventory ---
            demand_rows.append(
                {
                    "medicine_id": m.medicine_id,
                    "pharmacy_id": PHARMACY_ID,
                    "record_date": current_date.isoformat(),
                    "requested_quantity": requested_qty,
                    "dispensed_quantity": dispensed_qty,
                    "unmet_demand": unmet_demand,
                    "is_surge_day": is_surge_day,
                    "day_of_week": current_date.weekday(),
                    "month": current_date.month,
                }
            )

            in_transit_qty = sum(po.ordered_quantity for po in pending_orders)
            inventory_rows.append(
                {
                    "medicine_id": m.medicine_id,
                    "pharmacy_id": PHARMACY_ID,
                    "record_date": current_date.isoformat(),
                    "opening_stock": opening_stock,
                    "received_quantity": received_today,
                    "dispensed_quantity": dispensed_qty,
                    "damaged_quantity": damaged_qty,
                    "closing_stock": closing_stock,
                    "reserved_stock": reserved_stock,
                    "available_stock": available_stock,
                    "in_transit_quantity": in_transit_qty,
                }
            )

            # --- Step G: Independently detect stockout event from real inventory & unmet demand ---
            has_overdue_open_po = any(current_date > po.expected_delivery_date for po in pending_orders)
            if unmet_demand > 0:
                stockout_streak += 1
                stockout_type = "full_stockout" if available_stock == 0 and closing_stock == 0 else "partial_stockout"
                trigger_cause = _infer_trigger_cause(
                    had_delayed_delivery_recently=recent_delay_days_left > 0,
                    had_partial_delivery_recently=recent_partial_days_left > 0,
                    has_overdue_open_po=has_overdue_open_po,
                    is_surge_day=is_surge_day,
                    recent_surge=recent_surge_days_left > 0,
                )
                stockout_rows.append(
                    {
                        "event_id": f"SO-{stockout_counter:05d}",
                        "medicine_id": m.medicine_id,
                        "pharmacy_id": PHARMACY_ID,
                        "event_date": current_date.isoformat(),
                        "stockout_type": stockout_type,
                        "closing_stock": closing_stock,
                        "available_stock": available_stock,
                        "requested_quantity": requested_qty,
                        "dispensed_quantity": dispensed_qty,
                        "unmet_demand": unmet_demand,
                        "duration_days": stockout_streak,
                        "trigger_cause": trigger_cause,
                    }
                )
                stockout_counter += 1
            else:
                stockout_streak = 0

            # --- Step H: Reorder decision using ONLY information known on day t ---
            # (Imperfect rule-based replenishment allows real-world stockouts during delays/surges)
            inv_position = available_stock + in_transit_qty
            if inv_position <= reorder_point:
                raw_order_qty = max(m.min_order_quantity, target_stock_level - inv_position)
                ordered_qty = _round_pack(raw_order_qty, pack=10)

                # Sample supplier delivery behavior (amplified if supplier is in a disruption window)
                in_disruption = bool(disruption_mask[day_idx])
                eff_delay_prob = min(0.92, sup.delay_probability + (0.38 if in_disruption else 0.0))
                eff_mean_delay = sup.mean_delay_days * (1.85 if in_disruption else 1.0)
                eff_partial_prob = min(0.65, sup.partial_delivery_probability + (0.18 if in_disruption else 0.0))

                is_delayed = bool(rng.random() < eff_delay_prob)
                if is_delayed:
                    # Shifted Poisson/exponential-like integer delay >= 1 day
                    delay_days = int(1 + rng.poisson(max(0.5, eff_mean_delay - 1.0)))
                    max_allowed = sup.max_delay_days + (8 if in_disruption else 0)
                    delay_days = min(delay_days, max_allowed)
                else:
                    delay_days = 0

                is_partial = bool(rng.random() < eff_partial_prob)
                if is_partial:
                    fill_rate = float(rng.uniform(sup.min_fill_rate, 0.90))
                    recv_qty = max(1, int(round(ordered_qty * fill_rate)))
                else:
                    recv_qty = ordered_qty

                expected_delivery = current_date + timedelta(days=sup.expected_lead_time_days)
                actual_delivery = expected_delivery + timedelta(days=delay_days)

                pending_orders.append(
                    _PendingOrder(
                        po_id=f"PO-{po_counter:05d}",
                        supplier_id=sup.supplier_id,
                        medicine_id=m.medicine_id,
                        order_date=current_date,
                        expected_lead_time_days=sup.expected_lead_time_days,
                        expected_delivery_date=expected_delivery,
                        actual_delivery_date=actual_delivery,
                        ordered_quantity=ordered_qty,
                        received_quantity_on_arrival=recv_qty,
                        delay_days=delay_days,
                        is_delayed=is_delayed,
                        is_partial=is_partial,
                    )
                )
                po_counter += 1

            # Decrement recent-event memory counters and roll closing -> opening
            if recent_delay_days_left > 0:
                recent_delay_days_left -= 1
            if recent_partial_days_left > 0:
                recent_partial_days_left -= 1
            opening_stock = closing_stock

        # Persist orders still in transit past end_date WITHOUT leaking future delivery outcome
        for po in pending_orders:
            po_rows.append(
                {
                    "po_id": po.po_id,
                    "pharmacy_id": PHARMACY_ID,
                    "supplier_id": po.supplier_id,
                    "medicine_id": po.medicine_id,
                    "order_date": po.order_date.isoformat(),
                    "expected_lead_time_days": po.expected_lead_time_days,
                    "expected_delivery_date": po.expected_delivery_date.isoformat(),
                    "actual_delivery_date": None,
                    "ordered_quantity": po.ordered_quantity,
                    "received_quantity": 0,
                    "delay_days": None,
                    "is_delayed": None,
                    "is_partial": None,
                    "status": "pending",
                }
            )

    demand_df = pd.DataFrame(demand_rows)
    inventory_df = pd.DataFrame(inventory_rows)
    po_columns = [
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
    ]
    po_df = pd.DataFrame(po_rows, columns=po_columns).sort_values(["order_date", "po_id"]).reset_index(drop=True)
    stockout_columns = [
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
    ]
    stockout_df = pd.DataFrame(stockout_rows, columns=stockout_columns)

    datasets = {
        "medicines": medicines_df,
        "suppliers": suppliers_df,
        "demand_history": demand_df,
        "inventory_history": inventory_df,
        "purchase_orders": po_df,
        "stockout_events": stockout_df,
    }

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, df in datasets.items():
            df.to_csv(output_dir / f"{name}.csv", index=False)

        delivered_po = po_df[po_df["status"].isin(["delivered", "partial"])]
        total_med_days = len(demand_df)
        metadata = {
            "is_synthetic": True,
            "disclaimer": (
                "100% synthetic academic simulation data. Does not represent real hospital, "
                "supplier, or pharmacy observations. Not clinically validated."
            ),
            "pharmacy_id": PHARMACY_ID,
            "random_seed": seed,
            "simulation_start_date": start_date.isoformat(),
            "simulation_end_date": end_date.isoformat(),
            "num_days": num_days,
            "num_medicines": len(medicines_df),
            "num_suppliers": len(suppliers_df),
            "row_counts": {name: int(len(df)) for name, df in datasets.items()},
            "summary_stats": {
                "total_medicine_days": int(total_med_days),
                "stockout_days": int(len(stockout_df)),
                "stockout_day_rate": round(len(stockout_df) / max(1, total_med_days), 4),
                "medicines_with_stockouts": int(stockout_df["medicine_id"].nunique()) if len(stockout_df) else 0,
                "zero_demand_days": int((demand_df["requested_quantity"] == 0).sum()),
                "delivered_or_partial_pos": int(len(delivered_po)),
                "pending_pos": int((po_df["status"] == "pending").sum()),
                "delayed_po_rate": round(float(delivered_po["is_delayed"].mean()), 4) if len(delivered_po) else 0.0,
                "partial_po_rate": round(float(delivered_po["is_partial"].mean()), 4) if len(delivered_po) else 0.0,
                "stockout_causes": (
                    stockout_df["trigger_cause"].value_counts().to_dict() if len(stockout_df) else {}
                ),
            },
        }
        (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible synthetic pharmacy datasets.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Fixed random seed (default: 42).")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="Number of historical days (default: 730).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write generated CSV files.",
    )
    args = parser.parse_args()

    datasets = generate_datasets(seed=args.seed, num_days=args.days, output_dir=args.output_dir)
    meta = json.loads((args.output_dir / "metadata.json").read_text(encoding="utf-8"))
    print(f"Generated synthetic datasets in: {args.output_dir}")
    for name, df in datasets.items():
        print(f"  - {name}.csv: {len(df):,} rows, {len(df.columns)} columns")
    print(f"Summary stats: {json.dumps(meta['summary_stats'], indent=2)}")


if __name__ == "__main__":
    main()
