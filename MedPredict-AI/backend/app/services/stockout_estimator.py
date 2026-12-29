"""Day-by-day estimated stockout date simulator (Phase 7).

Uses ONLY information known on or before ``as_of_date``:
  - Current available stock
  - Phase 4 predicted daily demand
  - Open purchase orders known at cutoff (``order_date <= as_of_date`` and
    undelivered as of ``as_of_date``), using ``ordered_quantity`` and
    ``expected_delivery_date``.

Because supplier deliveries can be delayed, this module computes BOTH:
  1. ``estimated_stockout_date`` (assuming open POs arrive on expected dates)
  2. ``delay_adjusted_stockout_date`` (shifting open POs by historical
     ``supplier_avg_delay_days`` so pending PO arrival is never treated as certain).
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from backend.app.ml.demand_service import forecast_medicine
from ml.features.shortage_features import build_shortage_feature_table
from ml.preprocessing.shortage_data import load_shortage_dataset_from_db


def simulate_stockout_trajectory(
    *,
    available_stock: float,
    daily_forecasts: list[dict[str, Any]],
    as_of_date: date,
    open_pos: list[dict[str, Any]],
    delay_shift_days: int = 0,
) -> dict[str, Any]:
    """Simulate future daily inventory balances over ``daily_forecasts``.

    Returns the daily trajectory, first estimated stockout date (``None`` if
    stock never depletes to ``<= 0`` when demand > 0), and first unmet demand.
    """
    stock = float(max(0.0, available_stock))
    arrivals_by_date: dict[str, float] = {}
    for po in open_pos:
        exp_dt = date.fromisoformat(str(po["expected_delivery_date"]))
        adj_dt = exp_dt + timedelta(days=max(0, int(delay_shift_days)))
        # If an open PO is already overdue at as_of_date, do not assume it arrives before day 1
        if adj_dt <= as_of_date:
            adj_dt = as_of_date + timedelta(days=1 + max(0, int(delay_shift_days)))
        key = adj_dt.isoformat()
        arrivals_by_date[key] = arrivals_by_date.get(key, 0.0) + float(po["ordered_quantity"])

    projection: list[dict[str, Any]] = []
    stockout_date: str | None = None
    days_until_stockout: int | None = None
    first_unmet: float | None = None

    for step_row in daily_forecasts:
        dt_str = str(step_row["date"])
        day_ahead = int(step_row["day_ahead"])
        demand = float(max(0.0, step_row["predicted_demand"]))
        incoming = float(arrivals_by_date.get(dt_str, 0.0))

        starting = stock
        usable = starting + incoming
        ending = max(0.0, usable - demand)
        unmet = max(0.0, demand - usable)

        if stockout_date is None and demand > 0.0 and (unmet > 0.0 or ending <= 0.0):
            stockout_date = dt_str
            days_until_stockout = day_ahead
            first_unmet = round(unmet, 2) if unmet > 0.0 else 0.0

        projection.append(
            {
                "date": dt_str,
                "day_ahead": day_ahead,
                "starting_stock": round(starting, 2),
                "incoming_expected": round(incoming, 2),
                "projected_demand": round(demand, 2),
                "ending_stock": round(ending, 2),
                "unmet_demand": round(unmet, 2),
            }
        )
        stock = ending

    return {
        "estimated_stockout_date": stockout_date,
        "days_until_estimated_stockout": days_until_stockout,
        "first_unmet_demand_units": first_unmet,
        "daily_projection": projection,
    }


def extract_open_pos_at_cutoff(
    purchase_orders: pd.DataFrame,
    medicine_id: str,
    as_of_date: date,
) -> list[dict[str, Any]]:
    """Return open POs for ``medicine_id`` known at end of ``as_of_date``."""
    if purchase_orders.empty:
        return []
    po = purchase_orders.copy()
    po["medicine_id"] = po["medicine_id"].astype(str)
    po = po[(po["medicine_id"] == str(medicine_id)) & (po["status"] != "cancelled")]
    if po.empty:
        return []

    po["order_date"] = pd.to_datetime(po["order_date"]).dt.date
    po["expected_delivery_date"] = pd.to_datetime(po["expected_delivery_date"]).dt.date
    po["actual_delivery_date"] = pd.to_datetime(
        po["actual_delivery_date"], errors="coerce"
    ).dt.date

    open_rows = po[
        (po["order_date"] <= as_of_date)
        & (po["actual_delivery_date"].isna() | (po["actual_delivery_date"] > as_of_date))
    ].sort_values("expected_delivery_date")

    return [
        {
            "po_id": str(r["po_id"]),
            "order_date": r["order_date"].isoformat(),
            "expected_delivery_date": r["expected_delivery_date"].isoformat(),
            "ordered_quantity": int(r["ordered_quantity"]),
            "is_overdue": bool(r["expected_delivery_date"] < as_of_date),
        }
        for _, r in open_rows.iterrows()
    ]


def estimate_stockout_for_medicine(
    session: Session,
    medicine_id: str,
    horizon_days: int = 30,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Estimate stockout date for a medicine from PostgreSQL state + Phase 4 forecasts."""
    if horizon_days not in (7, 14, 30):
        raise ValueError("horizon_days must be 7, 14, or 30.")
    med_id = str(medicine_id).strip()
    if not med_id:
        raise ValueError("medicine_id must be a non-empty string.")

    data = load_shortage_dataset_from_db(session, medicine_id=med_id, as_of_date=as_of_date)
    if data["medicines"].empty or data["inventory_history"].empty or data["demand_history"].empty:
        raise ValueError(f"Insufficient PostgreSQL data for medicine_id='{med_id}'.")

    fc = forecast_medicine(
        session,
        med_id,
        horizon_days=horizon_days,
        model_type="lgbm",
        as_of_date=as_of_date,
        include_baseline=False,
    )
    cutoff = date.fromisoformat(fc["last_observed_date"])
    fc_df = pd.DataFrame(
        [
            {
                "medicine_id": med_id,
                "record_date": pd.Timestamp(cutoff),
                f"forecast_demand_{horizon_days}d": float(fc["total_forecasted_demand"]),
            }
        ]
    )
    feat_df = build_shortage_feature_table(
        data, forecast_df=fc_df, horizons=(horizon_days,), include_targets=False
    )
    latest_row = feat_df.sort_values("record_date").iloc[-1]

    avail = int(round(float(latest_row["available_stock"])))
    exp_lt = float(latest_row["expected_lead_time_days"])
    avg_delay = float(latest_row["supplier_avg_delay_days"])
    open_pos = extract_open_pos_at_cutoff(data["purchase_orders"], med_id, cutoff)

    nominal = simulate_stockout_trajectory(
        available_stock=avail,
        daily_forecasts=fc["daily_forecasts"],
        as_of_date=cutoff,
        open_pos=open_pos,
        delay_shift_days=0,
    )
    delay_days_int = int(math.ceil(max(0.0, avg_delay)))
    delayed = simulate_stockout_trajectory(
        available_stock=avail,
        daily_forecasts=fc["daily_forecasts"],
        as_of_date=cutoff,
        open_pos=open_pos,
        delay_shift_days=delay_days_int,
    )

    med_name = str(data["medicines"]["medicine_name"].iloc[0])
    return {
        "medicine_id": med_id,
        "medicine_name": med_name,
        "as_of_date": cutoff.isoformat(),
        "horizon_days": horizon_days,
        "current_available_stock": avail,
        "pending_po_quantity": sum(p["ordered_quantity"] for p in open_pos),
        "expected_supplier_lead_time_days": round(exp_lt, 2),
        "supplier_avg_delay_days": round(avg_delay, 2),
        "estimated_stockout_date": nominal["estimated_stockout_date"],
        "days_until_estimated_stockout": nominal["days_until_estimated_stockout"],
        "delay_adjusted_stockout_date": delayed["estimated_stockout_date"],
        "days_until_delay_adjusted_stockout": delayed["days_until_estimated_stockout"],
        "first_unmet_demand_units": nominal["first_unmet_demand_units"],
        "is_estimated": True,
        "is_guaranteed": False,
        "estimation_note": (
            "Estimated from Phase 4 LightGBM daily demand forecasts and open purchase orders "
            "known at cutoff. Not a guaranteed stockout date; supplier delays or demand surges "
            "may accelerate depletion."
        ),
        "open_purchase_orders": open_pos,
        "daily_projection": nominal["daily_projection"],
        "is_synthetic": True,
    }
