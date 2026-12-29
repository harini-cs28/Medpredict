"""What-if scenario simulation engine (Phase 7).

Operates strictly on in-memory copies of current medicine state and Phase 4
forecasts. Never modifies PostgreSQL records and never retrains ML models.
Re-scores the persisted Phase 5 LightGBM classifier on scenario-adjusted
features and projects inventory depletion day by day.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.database.models import Medicine
from backend.app.ml.demand_service import forecast_medicine
from backend.app.ml.shortage_service import load_shortage_artifacts
from backend.app.schemas.risk import ScenarioRequest
from backend.app.services.recommendation_engine import (
    compute_replenishment_metrics,
    select_preventive_action,
)
from backend.app.services.risk_engine import classify_overall_risk
from backend.app.services.stockout_estimator import (
    extract_open_pos_at_cutoff,
    simulate_stockout_trajectory,
)
from ml.features.shortage_features import COVERAGE_CAP_DAYS, build_shortage_feature_table
from ml.preprocessing.shortage_data import load_shortage_dataset_from_db


def _score_classifier(
    feature_row: dict[str, float],
    h_bundle: dict[str, Any],
) -> float:
    feat_cols: list[str] = h_bundle["feature_columns"]
    X = pd.DataFrame([feature_row], columns=feat_cols)
    prob = float(h_bundle["lightgbm_classifier"]["model"].predict_proba(X)[0, 1])
    return float(np.clip(prob, 0.0, 1.0))


def _evaluate_snapshot(
    *,
    source_type: str,
    available_stock: int,
    open_pos: list[dict[str, Any]],
    delay_shift_days: int,
    daily_forecasts: list[dict[str, Any]],
    base_features: dict[str, float],
    demand_scale: float,
    horizon_days: int,
    h_bundle: dict[str, Any],
    as_of_date: date,
    is_critical: bool,
    min_order_quantity: int,
    demand_std_14: float,
    lt_std: float,
    safety_buffer_days: float,
) -> dict[str, Any]:
    scaled_forecasts = [
        {
            "date": row["date"],
            "day_ahead": row["day_ahead"],
            "predicted_demand": round(float(row["predicted_demand"]) * demand_scale, 3),
        }
        for row in daily_forecasts
    ]
    total_fc = round(sum(r["predicted_demand"] for r in scaled_forecasts), 2)
    fc_daily = total_fc / float(horizon_days)

    incoming_qty = sum(int(p["ordered_quantity"]) for p in open_pos)
    eff_lt = float(base_features["expected_lead_time_days"]) + float(delay_shift_days)
    avg14_scaled = max(0.0, float(base_features["avg_demand_14"]) * demand_scale)

    if avg14_scaled > 0:
        cov_days = min(COVERAGE_CAP_DAYS, float(available_stock) / avg14_scaled)
        inv_pos_cov = min(COVERAGE_CAP_DAYS, float(available_stock + incoming_qty) / avg14_scaled)
    else:
        cov_days = COVERAGE_CAP_DAYS if available_stock > 0 else 0.0
        inv_pos_cov = COVERAGE_CAP_DAYS if (available_stock + incoming_qty) > 0 else 0.0

    fc_cov_ratio = (
        min(10.0, float(available_stock) / total_fc)
        if total_fc > 0
        else (10.0 if available_stock > 0 else 0.0)
    )

    adj_feat = dict(base_features)
    adj_feat["available_stock"] = float(available_stock)
    adj_feat["avg_demand_7"] = float(base_features["avg_demand_7"]) * demand_scale
    adj_feat["avg_demand_14"] = avg14_scaled
    adj_feat["avg_demand_30"] = float(base_features["avg_demand_30"]) * demand_scale
    adj_feat["stock_coverage_days"] = cov_days
    adj_feat["expected_lead_time_days"] = eff_lt
    adj_feat["incoming_po_quantity"] = float(incoming_qty)
    adj_feat["stock_to_lead_time_ratio"] = cov_days / max(eff_lt, 1.0)
    adj_feat["inventory_position_coverage_days"] = inv_pos_cov
    adj_feat[f"forecast_demand_{horizon_days}d"] = total_fc
    adj_feat[f"forecast_coverage_ratio_{horizon_days}d"] = fc_cov_ratio
    if delay_shift_days > 0:
        adj_feat["supplier_avg_delay_days"] = float(base_features["supplier_avg_delay_days"]) + float(delay_shift_days)

    prob = _score_classifier(adj_feat, h_bundle)
    sim = simulate_stockout_trajectory(
        available_stock=available_stock,
        daily_forecasts=scaled_forecasts,
        as_of_date=as_of_date,
        open_pos=open_pos,
        delay_shift_days=delay_shift_days,
    )

    risk_cat, _ = classify_overall_risk(
        prob_7d=prob if horizon_days == 7 else None,
        prob_14d=prob if horizon_days == 14 else None,
        prob_30d=prob if horizon_days == 30 else None,
        available_stock=available_stock,
        avg_daily_demand=fc_daily,
        stock_coverage_days=cov_days,
        expected_lead_time_days=eff_lt,
        days_until_estimated_stockout=sim["days_until_estimated_stockout"],
        safety_buffer_days=safety_buffer_days,
    )

    plan = compute_replenishment_metrics(
        available_stock=float(available_stock),
        confirmed_incoming_stock=float(incoming_qty),
        forecast_daily_demand=fc_daily,
        demand_std_14d=demand_std_14 * demand_scale,
        expected_lead_time_days=eff_lt,
        lead_time_std_days=lt_std + (0.5 * delay_shift_days),
        is_critical=is_critical,
        min_order_quantity=min_order_quantity,
        as_of_date=as_of_date,
        estimated_stockout_date=sim["estimated_stockout_date"],
    )

    primary_action, _, _, _, _, _ = select_preventive_action(
        overall_risk_category=risk_cat,
        available_stock=available_stock,
        confirmed_incoming_stock=incoming_qty,
        inventory_position=plan["inventory_position"],
        reorder_point=plan["reorder_point"],
        recommended_qty=plan["recommended_reorder_quantity"],
        recommended_reorder_date=plan["recommended_reorder_date"],
        as_of_date=as_of_date,
        has_overdue_open_po=bool(adj_feat["has_overdue_open_po"] >= 0.5),
        supplier_delay_rate=float(adj_feat["supplier_delay_rate"]),
        supplier_reliability=float(adj_feat["supplier_delivery_reliability"]),
        demand_volatility=float(adj_feat["demand_volatility"]),
        demand_growth_rate=float(adj_feat["demand_growth_rate"]),
        estimated_stockout_date=sim["estimated_stockout_date"],
        days_until_stockout=sim["days_until_estimated_stockout"],
        expected_lead_time_days=eff_lt,
        alternative_suppliers=[],
    )

    return {
        "source_type": source_type,
        "available_stock": int(available_stock),
        "incoming_po_quantity": int(incoming_qty),
        "effective_lead_time_days": round(eff_lt, 2),
        "total_horizon_demand": round(total_fc, 2),
        "stock_coverage_days": round(cov_days, 2),
        "shortage_probability": round(prob, 4),
        "risk_category": risk_cat,
        "estimated_stockout_date": sim["estimated_stockout_date"],
        "days_until_estimated_stockout": sim["days_until_estimated_stockout"],
        "recommended_reorder_quantity": plan["recommended_reorder_quantity"],
        "recommended_action": primary_action,
        "daily_projection": sim["daily_projection"],
    }


def run_what_if_scenario(
    session: Session,
    request: ScenarioRequest,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Run an in-memory what-if simulation without modifying PostgreSQL."""
    settings = get_settings()
    med_id = request.medicine_id
    horizon = int(request.horizon_days)

    bundle = load_shortage_artifacts()
    h_bundle = bundle["models_by_horizon"][horizon]
    data = load_shortage_dataset_from_db(session, medicine_id=med_id, as_of_date=as_of_date)
    if data["medicines"].empty or data["inventory_history"].empty or data["demand_history"].empty:
        raise ValueError(f"Insufficient PostgreSQL data for medicine_id='{med_id}'.")

    med_db = session.execute(
        select(Medicine.medicine_name, Medicine.is_critical, Medicine.min_order_quantity).where(
            Medicine.medicine_id == med_id
        )
    ).one()

    fc = forecast_medicine(
        session, med_id, horizon_days=horizon, model_type="lgbm", as_of_date=as_of_date, include_baseline=False
    )
    cutoff = date.fromisoformat(fc["last_observed_date"])
    fc_df = pd.DataFrame(
        [
            {
                "medicine_id": med_id,
                "record_date": pd.Timestamp(cutoff),
                f"forecast_demand_{horizon}d": float(fc["total_forecasted_demand"]),
            }
        ]
    )
    feat_df = build_shortage_feature_table(
        data, forecast_df=fc_df, horizons=(horizon,), include_targets=False
    )
    latest_row = feat_df.sort_values("record_date").iloc[-1]
    base_features = {col: float(latest_row[col]) for col in h_bundle["feature_columns"]}

    dem_tail = (
        data["demand_history"].sort_values("record_date")["requested_quantity"].tail(14).to_numpy(dtype=float)
    )
    demand_std_14 = float(np.std(dem_tail, ddof=1)) if len(dem_tail) >= 2 else 0.0
    open_pos = extract_open_pos_at_cutoff(data["purchase_orders"], med_id, cutoff)

    # Baseline (forecast-based)
    base_avail = int(round(base_features["available_stock"]))
    baseline = _evaluate_snapshot(
        source_type="forecast_based_baseline",
        available_stock=base_avail,
        open_pos=[dict(p) for p in open_pos],
        delay_shift_days=0,
        daily_forecasts=fc["daily_forecasts"],
        base_features=base_features,
        demand_scale=1.0,
        horizon_days=horizon,
        h_bundle=h_bundle,
        as_of_date=cutoff,
        is_critical=bool(med_db.is_critical),
        min_order_quantity=int(med_db.min_order_quantity),
        demand_std_14=demand_std_14,
        lt_std=1.0,
        safety_buffer_days=float(settings.safety_buffer_days),
    )

    # Simulated scenario (in-memory assumptions only)
    sim_avail = base_avail
    if request.inventory_reduction_pct > 0:
        sim_avail = int(round(sim_avail * (1.0 - request.inventory_reduction_pct / 100.0)))
    if request.inventory_reduction_units > 0:
        sim_avail = max(0, sim_avail - int(request.inventory_reduction_units))

    sim_open_pos = [dict(p) for p in open_pos]
    if request.additional_incoming_units > 0:
        sim_open_pos.append(
            {
                "po_id": "SIM-PO",
                "order_date": cutoff.isoformat(),
                "expected_delivery_date": (
                    cutoff + timedelta(days=int(request.additional_incoming_arrival_days))
                ).isoformat(),
                "ordered_quantity": int(request.additional_incoming_units),
                "is_overdue": False,
            }
        )

    demand_scale = max(0.0, 1.0 + (float(request.demand_increase_pct) / 100.0))
    simulated = _evaluate_snapshot(
        source_type="user_scenario_assumption",
        available_stock=sim_avail,
        open_pos=sim_open_pos,
        delay_shift_days=int(request.supplier_delay_days),
        daily_forecasts=fc["daily_forecasts"],
        base_features=base_features,
        demand_scale=demand_scale,
        horizon_days=horizon,
        h_bundle=h_bundle,
        as_of_date=cutoff,
        is_critical=bool(med_db.is_critical),
        min_order_quantity=int(med_db.min_order_quantity),
        demand_std_14=demand_std_14,
        lt_std=1.0,
        safety_buffer_days=float(settings.safety_buffer_days),
    )

    b_days = baseline["days_until_estimated_stockout"]
    s_days = simulated["days_until_estimated_stockout"]
    days_delta = (s_days - b_days) if (b_days is not None and s_days is not None) else None

    return {
        "medicine_id": med_id,
        "medicine_name": str(med_db.medicine_name),
        "as_of_date": cutoff.isoformat(),
        "horizon_days": horizon,
        "scenario_inputs": request,
        "baseline": baseline,
        "simulated": simulated,
        "probability_delta": round(
            simulated["shortage_probability"] - baseline["shortage_probability"], 4
        ),
        "stockout_days_delta": days_delta,
        "additional_reorder_quantity": max(
            0, simulated["recommended_reorder_quantity"] - baseline["recommended_reorder_quantity"]
        ),
        "model_version": bundle["model_version"],
        "simulation_disclaimer": (
            "What-if simulation output based on user-supplied assumptions applied to in-memory "
            "copies of current inventory and Phase 4 demand forecasts. Database records were not modified."
        ),
        "is_synthetic": True,
    }
