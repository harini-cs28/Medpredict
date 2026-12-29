"""Preventive procurement recommendation engine (Phase 7).

Computes safety stock, reorder point, recommended reorder quantity, latest safe
reorder date, and concrete operational actions from Phase 4 demand forecasts,
Phase 5/7 risk assessments, open POs, and supplier reliability records.

Never hardcodes medicine-specific rules, never places automatic purchase orders,
and never recommends clinical medicine substitutions.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models import Medicine, Supplier
from backend.app.services.risk_engine import assess_all_medicines_risk, assess_medicine_risk
from backend.app.services.stockout_estimator import extract_open_pos_at_cutoff
from ml.preprocessing.shortage_data import load_shortage_dataset_from_db

SERVICE_Z_CRITICAL = 1.96  # ~97.5% one-sided service level for critical medicines
SERVICE_Z_STANDARD = 1.65  # ~95.0% one-sided service level for standard medicines
CYCLE_DAYS_DEFAULT = 14.0


def compute_replenishment_metrics(
    *,
    available_stock: float,
    confirmed_incoming_stock: float,
    forecast_daily_demand: float,
    demand_std_14d: float,
    expected_lead_time_days: float,
    lead_time_std_days: float,
    is_critical: bool,
    min_order_quantity: int = 1,
    cycle_days: float = CYCLE_DAYS_DEFAULT,
    as_of_date: date,
    estimated_stockout_date: str | None,
) -> dict[str, Any]:
    """Pure, deterministic safety-stock, ROP, reorder quantity, and reorder date math."""
    d_bar = max(0.0, float(forecast_daily_demand))
    sigma_d = max(0.0, float(demand_std_14d))
    lt = max(1.0, float(expected_lead_time_days))
    sigma_lt = max(0.0, float(lead_time_std_days))
    z = SERVICE_Z_CRITICAL if is_critical else SERVICE_Z_STANDARD

    if d_bar == 0.0 and sigma_d == 0.0:
        safety_stock = 0
        expected_lt_demand = 0.0
        reorder_point = 0
    else:
        combined_std = math.sqrt((lt * (sigma_d ** 2)) + ((d_bar ** 2) * (sigma_lt ** 2)))
        safety_stock = int(math.ceil(z * combined_std))
        expected_lt_demand = round(d_bar * lt, 2)
        reorder_point = int(math.ceil(expected_lt_demand + safety_stock))

    inv_position = int(round(max(0.0, available_stock) + max(0.0, confirmed_incoming_stock)))
    target_stock = int(math.ceil(reorder_point + (cycle_days * d_bar)))

    raw_order_qty = max(0, target_stock - inv_position)
    if raw_order_qty > 0 and min_order_quantity > 1:
        recommended_qty = max(min_order_quantity, raw_order_qty)
    else:
        recommended_qty = raw_order_qty

    recommended_reorder_date: str | None = None
    if estimated_stockout_date is not None:
        so_dt = date.fromisoformat(estimated_stockout_date)
        latest_safe = so_dt - timedelta(days=int(math.ceil(lt)))
        recommended_reorder_date = max(as_of_date, latest_safe).isoformat()
    elif inv_position <= reorder_point and d_bar > 0:
        recommended_reorder_date = as_of_date.isoformat()

    return {
        "safety_stock": safety_stock,
        "expected_demand_during_lead_time": expected_lt_demand,
        "reorder_point": reorder_point,
        "inventory_position": inv_position,
        "recommended_reorder_quantity": int(recommended_qty),
        "recommended_reorder_date": recommended_reorder_date,
    }


def _find_alternative_suppliers(
    suppliers_df: pd.DataFrame,
    current_supplier_id: str | None,
    current_reliability_pct: float,
) -> list[dict[str, Any]]:
    """Suggest higher-reliability active suppliers from the supplier catalog."""
    if suppliers_df.empty:
        return []
    candidates = suppliers_df[
        (suppliers_df["is_active"] == True)  # noqa: E712
        & (suppliers_df["supplier_id"].astype(str) != str(current_supplier_id))
        & (suppliers_df["reliability_score"] > current_reliability_pct + 5.0)
    ].sort_values(["reliability_score", "expected_lead_time_days"], ascending=[False, True])

    return [
        {
            "supplier_id": str(r["supplier_id"]),
            "supplier_name": str(r["supplier_name"]),
            "expected_lead_time_days": int(r["expected_lead_time_days"]),
            "reliability_score": round(float(r["reliability_score"]), 2),
        }
        for _, r in candidates.head(3).iterrows()
    ]


def select_preventive_action(
    *,
    overall_risk_category: str,
    available_stock: int,
    confirmed_incoming_stock: int,
    inventory_position: int,
    reorder_point: int,
    recommended_qty: int,
    recommended_reorder_date: str | None,
    as_of_date: date,
    has_overdue_open_po: bool,
    supplier_delay_rate: float | None,
    supplier_reliability: float | None,
    demand_volatility: float,
    demand_growth_rate: float,
    estimated_stockout_date: str | None,
    days_until_stockout: int | None,
    expected_lead_time_days: float,
    alternative_suppliers: list[dict[str, Any]],
) -> tuple[str, list[str], str, str | None, str, str]:
    """Select primary & secondary preventive actions, urgency, date, and rationale."""
    secondary: list[str] = []

    if has_overdue_open_po or (
        confirmed_incoming_stock > 0 and (supplier_delay_rate or 0.0) >= 0.30
    ):
        secondary.append("Contact supplier to confirm delivery")

    if (supplier_reliability is not None and supplier_reliability < 0.70) and alternative_suppliers:
        secondary.append("Identify an alternative approved supplier")

    if demand_volatility >= 0.35:
        secondary.append("Increase safety stock")
    if demand_growth_rate >= 0.15:
        secondary.append("Monitor demand more frequently")

    # Primary action selection
    if available_stock <= 0 or overall_risk_category == "Critical":
        primary = "Reorder immediately"
        urgency = "Immediate"
        action_date = as_of_date.isoformat()
        reason = (
            f"Critical shortage risk: available stock ({available_stock} units) and "
            f"estimated depletion ({estimated_stockout_date or 'imminent'}) require immediate replenishment."
        )
        risk_addressed = "Prevents imminent or ongoing stockout and unmet patient demand."
    elif overall_risk_category == "High" or (
        inventory_position <= reorder_point and recommended_qty > 0
    ):
        if has_overdue_open_po and recommended_qty == 0:
            primary = "Contact supplier to confirm delivery"
            urgency = "High"
            action_date = as_of_date.isoformat()
            reason = (
                f"Inventory position ({inventory_position} units) relies on {confirmed_incoming_stock} "
                f"incoming units with an overdue purchase order."
            )
            risk_addressed = "Mitigates supplier delivery delay risk before stock depletes."
        else:
            primary = "Reorder immediately"
            urgency = "High"
            action_date = recommended_reorder_date or as_of_date.isoformat()
            reason = (
                f"High shortage risk with inventory position ({inventory_position}) at or below "
                f"reorder point ({reorder_point}) over {expected_lead_time_days:.1f}d lead time."
            )
            risk_addressed = "Restores stock above reorder point before lead-time depletion."
    elif overall_risk_category == "Moderate":
        days_left = 7
        if recommended_reorder_date is not None:
            delta = (date.fromisoformat(recommended_reorder_date) - as_of_date).days
            days_left = max(1, min(14, delta))
        primary = f"Reorder within {days_left} days"
        urgency = "Moderate"
        action_date = recommended_reorder_date or (as_of_date + timedelta(days=days_left)).isoformat()
        reason = (
            f"Moderate shortage risk; placing a replenishment order within {days_left} day(s) "
            f"keeps inventory above safety stock."
        )
        risk_addressed = "Closes projected coverage gap ahead of supplier lead time."
    else:
        if "Increase safety stock" in secondary:
            primary = "Increase safety stock"
            urgency = "Low"
            action_date = (as_of_date + timedelta(days=7)).isoformat()
            reason = f"Low immediate risk, but demand volatility ({demand_volatility:.2f}) is elevated."
            risk_addressed = "Improves buffer against sudden demand spikes."
        elif "Monitor demand more frequently" in secondary:
            primary = "Monitor demand more frequently"
            urgency = "Low"
            action_date = (as_of_date + timedelta(days=7)).isoformat()
            reason = f"Low immediate risk, but recent demand growth ({demand_growth_rate:+.1%}) is rising."
            risk_addressed = "Enables early detection if demand acceleration continues."
        else:
            primary = "No immediate action required"
            urgency = "Low"
            action_date = None
            reason = (
                f"Low shortage risk; inventory position ({inventory_position} units) exceeds "
                f"reorder point ({reorder_point} units)."
            )
            risk_addressed = "Routine monitoring maintains target service level."

    # Deduplicate secondary actions against primary
    secondary = [s for s in dict.fromkeys(secondary) if s != primary]
    return primary, secondary, urgency, action_date, reason, risk_addressed


def _build_recommendation_from_risk(
    *,
    risk: dict[str, Any],
    med_meta: dict[str, Any],
    demand_std_14d: float,
    demand_growth_rate: float,
    lead_time_std_days: float,
    has_overdue_open_po: bool,
    suppliers_df: pd.DataFrame,
) -> dict[str, Any]:
    as_of_dt = date.fromisoformat(risk["assessment_date"])
    fc14_total = float(risk["forecasted_demand"]["horizon_14d"] or 0.0)
    fc_daily = fc14_total / 14.0
    exp_lt = float(risk["expected_supplier_lead_time_days"] or 7.0)

    plan = compute_replenishment_metrics(
        available_stock=float(risk["current_available_stock"]),
        confirmed_incoming_stock=float(risk["pending_po_quantity"]),
        forecast_daily_demand=fc_daily,
        demand_std_14d=demand_std_14d,
        expected_lead_time_days=exp_lt,
        lead_time_std_days=lead_time_std_days,
        is_critical=bool(risk["is_critical"]),
        min_order_quantity=int(med_meta["min_order_quantity"]),
        as_of_date=as_of_dt,
        estimated_stockout_date=risk["estimated_stockout_date"],
    )

    sup_rel = risk["supplier_delivery_reliability"]
    rel_pct = (sup_rel * 100.0) if sup_rel is not None else 100.0
    alt_sups = _find_alternative_suppliers(
        suppliers_df, med_meta.get("primary_supplier_id"), rel_pct
    )

    primary, secondary, urgency, action_date, reason, risk_addressed = select_preventive_action(
        overall_risk_category=risk["overall_risk_category"],
        available_stock=risk["current_available_stock"],
        confirmed_incoming_stock=risk["pending_po_quantity"],
        inventory_position=plan["inventory_position"],
        reorder_point=plan["reorder_point"],
        recommended_qty=plan["recommended_reorder_quantity"],
        recommended_reorder_date=plan["recommended_reorder_date"],
        as_of_date=as_of_dt,
        has_overdue_open_po=has_overdue_open_po,
        supplier_delay_rate=risk["supplier_delay_rate"],
        supplier_reliability=sup_rel,
        demand_volatility=float(risk["demand_volatility"]),
        demand_growth_rate=demand_growth_rate,
        estimated_stockout_date=risk["estimated_stockout_date"],
        days_until_stockout=risk["days_until_estimated_stockout"],
        expected_lead_time_days=exp_lt,
        alternative_suppliers=alt_sups,
    )

    return {
        "medicine_id": risk["medicine_id"],
        "medicine_name": risk["medicine_name"],
        "as_of_date": risk["assessment_date"],
        "overall_risk_category": risk["overall_risk_category"],
        "recommended_action": primary,
        "secondary_actions": secondary,
        "urgency": urgency,
        "reason": reason,
        "suggested_action_date": action_date,
        "recommended_reorder_date": plan["recommended_reorder_date"],
        "recommended_reorder_quantity": plan["recommended_reorder_quantity"],
        "reorder_point": plan["reorder_point"],
        "safety_stock": plan["safety_stock"],
        "current_available_stock": risk["current_available_stock"],
        "confirmed_incoming_stock": risk["pending_po_quantity"],
        "inventory_position": plan["inventory_position"],
        "expected_demand_during_lead_time": plan["expected_demand_during_lead_time"],
        "forecasted_demand_14d": round(fc14_total, 2),
        "estimated_stockout_date": risk["estimated_stockout_date"],
        "risk_addressed": risk_addressed,
        "alternative_suppliers": alt_sups if "Identify an alternative approved supplier" in ([primary] + secondary) else [],
        "is_synthetic": True,
    }


def generate_recommendation_for_medicine(
    session: Session,
    medicine_id: str,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Generate preventive procurement recommendation for a single medicine."""
    risk = assess_medicine_risk(session, medicine_id, as_of_date=as_of_date, include_shap=False)
    med_id = risk["medicine_id"]
    cutoff = date.fromisoformat(risk["assessment_date"])

    med_row = session.execute(
        select(
            Medicine.medicine_id,
            Medicine.primary_supplier_id,
            Medicine.min_order_quantity,
        ).where(Medicine.medicine_id == med_id)
    ).one()

    data = load_shortage_dataset_from_db(session, medicine_id=med_id, as_of_date=cutoff)
    dem_vals = (
        data["demand_history"]
        .sort_values("record_date")["requested_quantity"]
        .tail(30)
        .to_numpy(dtype=float)
    )
    demand_std_14 = float(np.std(dem_vals[-14:], ddof=1)) if len(dem_vals) >= 2 else 0.0
    avg7 = float(np.mean(dem_vals[-7:])) if len(dem_vals) >= 1 else 0.0
    avg30 = float(np.mean(dem_vals)) if len(dem_vals) >= 1 else 0.0
    growth_rate = (avg7 - avg30) / (avg30 + 1.0)

    open_pos = extract_open_pos_at_cutoff(data["purchase_orders"], med_id, cutoff)
    has_overdue = any(p["is_overdue"] for p in open_pos)

    # Supplier delay std from historical deliveries <= cutoff
    pos_del = data["purchase_orders"]
    pos_del = pos_del[
        (pos_del["supplier_id"].astype(str) == str(med_row.primary_supplier_id))
        & pos_del["status"].isin(["delivered", "partial"])
        & pos_del["delay_days"].notna()
    ]
    lt_std = (
        float(np.std(pos_del["delay_days"].to_numpy(dtype=float), ddof=1))
        if len(pos_del) >= 2
        else 1.0
    )

    sup_rows = session.execute(
        select(
            Supplier.supplier_id,
            Supplier.supplier_name,
            Supplier.expected_lead_time_days,
            Supplier.reliability_score,
            Supplier.is_active,
        )
    ).all()
    suppliers_df = pd.DataFrame(
        sup_rows,
        columns=[
            "supplier_id",
            "supplier_name",
            "expected_lead_time_days",
            "reliability_score",
            "is_active",
        ],
    )

    return _build_recommendation_from_risk(
        risk=risk,
        med_meta={
            "primary_supplier_id": med_row.primary_supplier_id,
            "min_order_quantity": med_row.min_order_quantity,
        },
        demand_std_14d=demand_std_14,
        demand_growth_rate=growth_rate,
        lead_time_std_days=lt_std,
        has_overdue_open_po=has_overdue,
        suppliers_df=suppliers_df,
    )


def generate_all_recommendations(
    session: Session,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Generate preventive procurement recommendations for all medicines."""
    risk_batch = assess_all_medicines_risk(session, as_of_date=as_of_date, include_shap=False)
    if not risk_batch["items"]:
        return {"total": 0, "as_of_date": "", "items": []}

    cutoff = date.fromisoformat(risk_batch["as_of_date"])
    data = load_shortage_dataset_from_db(session, as_of_date=cutoff)

    med_rows = session.execute(
        select(
            Medicine.medicine_id,
            Medicine.primary_supplier_id,
            Medicine.min_order_quantity,
        )
    ).all()
    med_meta_map = {
        r.medicine_id: {
            "primary_supplier_id": r.primary_supplier_id,
            "min_order_quantity": r.min_order_quantity,
        }
        for r in med_rows
    }

    dem_by_med = {
        str(mid): grp.sort_values("record_date")["requested_quantity"].to_numpy(dtype=float)
        for mid, grp in data["demand_history"].groupby("medicine_id")
    }
    po_df = data["purchase_orders"]
    sup_lt_std: dict[str, float] = {}
    if not po_df.empty:
        del_po = po_df[po_df["status"].isin(["delivered", "partial"]) & po_df["delay_days"].notna()]
        for sid, grp in del_po.groupby("supplier_id"):
            vals = grp["delay_days"].to_numpy(dtype=float)
            sup_lt_std[str(sid)] = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 1.0

    items = []
    for risk in risk_batch["items"]:
        mid = risk["medicine_id"]
        dem_arr = dem_by_med.get(mid, np.array([], dtype=float))
        tail30 = dem_arr[-30:]
        demand_std_14 = float(np.std(tail30[-14:], ddof=1)) if len(tail30) >= 2 else 0.0
        avg7 = float(np.mean(tail30[-7:])) if len(tail30) >= 1 else 0.0
        avg30 = float(np.mean(tail30)) if len(tail30) >= 1 else 0.0
        growth = (avg7 - avg30) / (avg30 + 1.0)
        open_pos = extract_open_pos_at_cutoff(po_df, mid, cutoff)
        has_overdue = any(p["is_overdue"] for p in open_pos)
        meta = med_meta_map[mid]
        lt_std = sup_lt_std.get(str(meta["primary_supplier_id"]), 1.0)

        items.append(
            _build_recommendation_from_risk(
                risk=risk,
                med_meta=meta,
                demand_std_14d=demand_std_14,
                demand_growth_rate=growth,
                lead_time_std_days=lt_std,
                has_overdue_open_po=has_overdue,
                suppliers_df=data["suppliers"],
            )
        )

    return {
        "total": len(items),
        "as_of_date": risk_batch["as_of_date"],
        "items": items,
    }
