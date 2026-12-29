"""Unified medicine risk intelligence engine (Phase 7).

Combines Phase 4 demand forecasts, Phase 5 shortage probabilities (7/14/30d),
Phase 6 SHAP TreeExplainer attributions, inventory coverage, supplier
reliability, pending POs, and estimated stockout dates into a single structured
risk assessment without duplicating model training or feature logic.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.ml.demand_service import forecast_all_medicines, forecast_medicine
from backend.app.ml.explain_service import explain_medicine_shortage
from backend.app.ml.shortage_service import (
    load_shortage_artifacts,
    predict_shortage_batch,
    predict_shortage_for_medicine,
)
from backend.app.services.stockout_estimator import (
    extract_open_pos_at_cutoff,
    simulate_stockout_trajectory,
)
from ml.features.shortage_features import SHORTAGE_HORIZONS, build_shortage_feature_table
from ml.preprocessing.shortage_data import load_shortage_dataset_from_db


def classify_overall_risk(
    *,
    prob_7d: float | None,
    prob_14d: float | None,
    prob_30d: float | None,
    available_stock: float,
    avg_daily_demand: float,
    stock_coverage_days: float,
    expected_lead_time_days: float | None,
    days_until_estimated_stockout: int | None,
    safety_buffer_days: float = 3.0,
) -> tuple[str, str]:
    """Transparent rule-based overall risk classification across horizons.

    Never averages probabilities across 7/14/30-day horizons. Evaluates
    short-term urgency, coverage vs lead-time gap, and estimated depletion.
    """
    p7 = prob_7d if prob_7d is not None else 0.0
    p14 = prob_14d if prob_14d is not None else 0.0
    p30 = prob_30d if prob_30d is not None else 0.0
    lt = expected_lead_time_days if expected_lead_time_days is not None else 7.0
    coverage_gap = (lt + safety_buffer_days) - stock_coverage_days

    if available_stock <= 0 and avg_daily_demand > 0:
        return "Critical", "Available stock is 0 with active daily demand."
    if days_until_estimated_stockout is not None and days_until_estimated_stockout <= 3:
        return (
            "Critical",
            f"Projected stock depletion in {days_until_estimated_stockout} day(s).",
        )
    if p7 >= 0.80:
        return "Critical", f"7-day shortage probability is {p7:.1%} (>= 80% critical threshold)."
    if p7 >= 0.60 and stock_coverage_days < lt:
        return (
            "Critical",
            f"7-day probability is {p7:.1%} and stock coverage ({stock_coverage_days:.1f}d) is below lead time ({lt:.1f}d).",
        )

    if p7 >= 0.60:
        return "High", f"7-day shortage probability is {p7:.1%} (>= 60% high threshold)."
    if p14 >= 0.70:
        return "High", f"14-day shortage probability is {p14:.1%} (>= 70% high threshold)."
    if p30 >= 0.80 and coverage_gap > 0:
        return (
            "High",
            f"30-day shortage probability is {p30:.1%} with a {coverage_gap:.1f}-day coverage gap.",
        )
    if days_until_estimated_stockout is not None and days_until_estimated_stockout <= lt:
        return (
            "High",
            f"Estimated stockout in {days_until_estimated_stockout} days is within supplier lead time ({lt:.1f}d).",
        )

    if p7 >= 0.30 or p14 >= 0.45 or p30 >= 0.60:
        return (
            "Moderate",
            f"Elevated medium/long-horizon risk (7d={p7:.1%}, 14d={p14:.1%}, 30d={p30:.1%}).",
        )
    if coverage_gap > 0 and avg_daily_demand > 0:
        return (
            "Moderate",
            f"Stock coverage ({stock_coverage_days:.1f}d) is below lead time + {safety_buffer_days:.0f}d safety buffer.",
        )

    return "Low", "Stock coverage and multi-horizon ML probabilities are within safe operating thresholds."


def _assemble_risk_payload(
    *,
    med_id: str,
    med_row: pd.Series,
    feat_row: pd.Series,
    fc_7: dict[str, Any],
    fc_14: dict[str, Any],
    fc_30: dict[str, Any],
    p_7: float | None,
    p_14: float | None,
    p_30: float | None,
    open_pos: list[dict[str, Any]],
    shap_summary: dict[str, Any],
    model_version: str,
    safety_buffer_days: float,
) -> dict[str, Any]:
    cutoff_date = date.fromisoformat(str(fc_30["last_observed_date"]))
    avail = int(round(float(feat_row["available_stock"])))
    avg14 = float(feat_row["avg_demand_14"])
    cov_days = float(feat_row["stock_coverage_days"])
    supplier_missing = bool(float(feat_row["supplier_missing"]) >= 0.5)
    exp_lt = None if supplier_missing else round(float(feat_row["expected_lead_time_days"]), 2)
    sup_rel = None if supplier_missing else round(float(feat_row["supplier_delivery_reliability"]), 4)
    sup_delay = None if supplier_missing else round(float(feat_row["supplier_delay_rate"]), 4)

    sim = simulate_stockout_trajectory(
        available_stock=avail,
        daily_forecasts=fc_30["daily_forecasts"],
        as_of_date=cutoff_date,
        open_pos=open_pos,
        delay_shift_days=0,
    )

    overall_cat, reason = classify_overall_risk(
        prob_7d=p_7,
        prob_14d=p_14,
        prob_30d=p_30,
        available_stock=avail,
        avg_daily_demand=avg14,
        stock_coverage_days=cov_days,
        expected_lead_time_days=exp_lt,
        days_until_estimated_stockout=sim["days_until_estimated_stockout"],
        safety_buffer_days=safety_buffer_days,
    )

    drivers = shap_summary.get("positive_risk_drivers", []) if shap_summary.get("available") else []
    protectors = shap_summary.get("negative_risk_mitigators", []) if shap_summary.get("available") else []

    return {
        "medicine_id": med_id,
        "medicine_name": str(med_row["medicine_name"]),
        "category": str(med_row["category"]),
        "is_critical": bool(med_row["is_critical"]),
        "assessment_date": cutoff_date.isoformat(),
        "assessment_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "current_available_stock": avail,
        "avg_daily_demand_14d": round(avg14, 2),
        "demand_volatility": round(float(feat_row["demand_volatility"]), 4),
        "forecasted_demand": {
            "horizon_7d": round(float(fc_7["total_forecasted_demand"]), 2),
            "horizon_14d": round(float(fc_14["total_forecasted_demand"]), 2),
            "horizon_30d": round(float(fc_30["total_forecasted_demand"]), 2),
        },
        "shortage_probabilities": {
            "horizon_7d": round(float(p_7), 4) if p_7 is not None else None,
            "horizon_14d": round(float(p_14), 4) if p_14 is not None else None,
            "horizon_30d": round(float(p_30), 4) if p_30 is not None else None,
        },
        "stock_coverage_days": round(cov_days, 2),
        "expected_supplier_lead_time_days": exp_lt,
        "supplier_missing": supplier_missing,
        "supplier_delivery_reliability": sup_rel,
        "supplier_delay_rate": sup_delay,
        "pending_po_quantity": int(round(float(feat_row["incoming_po_quantity"]))),
        "historical_shortage_freq_90d": round(float(feat_row["historical_shortage_freq_90d"]), 4),
        "estimated_stockout_date": sim["estimated_stockout_date"],
        "days_until_estimated_stockout": sim["days_until_estimated_stockout"],
        "overall_risk_category": overall_cat,
        "risk_classification_reason": reason,
        "main_risk_drivers": drivers,
        "main_protective_factors": protectors,
        "shap_explanation": shap_summary,
        "model_version": model_version,
        "calibration_disclaimer": (
            "Synthetic model probabilities; consult evaluated calibration metrics (Brier/ECE) "
            "before interpreting values as real-world probabilities."
        ),
        "is_synthetic": True,
    }


def assess_medicine_risk(
    session: Session,
    medicine_id: str,
    as_of_date: date | None = None,
    *,
    include_shap: bool = True,
) -> dict[str, Any]:
    """Compute unified risk assessment for a single medicine."""
    med_id = str(medicine_id).strip()
    if not med_id:
        raise ValueError("medicine_id must be a non-empty string.")

    settings = get_settings()
    bundle = load_shortage_artifacts()
    data = load_shortage_dataset_from_db(session, medicine_id=med_id, as_of_date=as_of_date)
    if data["medicines"].empty or data["inventory_history"].empty or data["demand_history"].empty:
        raise ValueError(f"Insufficient PostgreSQL data for medicine_id='{med_id}'.")

    fc_7 = forecast_medicine(session, med_id, horizon_days=7, as_of_date=as_of_date, include_baseline=False)
    fc_14 = forecast_medicine(session, med_id, horizon_days=14, as_of_date=as_of_date, include_baseline=False)
    fc_30 = forecast_medicine(session, med_id, horizon_days=30, as_of_date=as_of_date, include_baseline=False)

    p_7 = predict_shortage_for_medicine(session, med_id, horizon_days=7, as_of_date=as_of_date)["shortage_probability"]
    p_14 = predict_shortage_for_medicine(session, med_id, horizon_days=14, as_of_date=as_of_date)["shortage_probability"]
    p_30 = predict_shortage_for_medicine(session, med_id, horizon_days=30, as_of_date=as_of_date)["shortage_probability"]

    cutoff = date.fromisoformat(fc_30["last_observed_date"])
    fc_df = pd.DataFrame(
        [
            {
                "medicine_id": med_id,
                "record_date": pd.Timestamp(cutoff),
                "forecast_demand_7d": fc_7["total_forecasted_demand"],
                "forecast_demand_14d": fc_14["total_forecasted_demand"],
                "forecast_demand_30d": fc_30["total_forecasted_demand"],
            }
        ]
    )
    feat_df = build_shortage_feature_table(
        data, forecast_df=fc_df, horizons=SHORTAGE_HORIZONS, include_targets=False
    )
    latest_row = feat_df.sort_values("record_date").iloc[-1]
    open_pos = extract_open_pos_at_cutoff(data["purchase_orders"], med_id, cutoff)

    shap_summary: dict[str, Any]
    if include_shap:
        try:
            exp = explain_medicine_shortage(session, med_id, horizon_days=7, as_of_date=as_of_date, top_k=5)
            shap_summary = {
                "available": True,
                "status": "ok",
                "model_name": exp["model_name"],
                "model_version": exp["model_version"],
                "explainer_type": exp["explainer_type"],
                "horizon_days": 7,
                "base_value_log_odds": exp["base_value_log_odds"],
                "predicted_log_odds": exp["predicted_log_odds"],
                "additivity_error": exp["additivity_error"],
                "positive_risk_drivers": exp["positive_risk_drivers"],
                "negative_risk_mitigators": exp["negative_risk_mitigators"],
                "human_readable_reasons": exp["summary_reasons"],
            }
        except Exception as exc:
            shap_summary = {
                "available": False,
                "status": f"unavailable: {type(exc).__name__}",
                "positive_risk_drivers": [],
                "negative_risk_mitigators": [],
                "human_readable_reasons": [],
            }
    else:
        shap_summary = {
            "available": False,
            "status": "not_requested",
            "positive_risk_drivers": [],
            "negative_risk_mitigators": [],
            "human_readable_reasons": [],
        }

    return _assemble_risk_payload(
        med_id=med_id,
        med_row=data["medicines"].iloc[0],
        feat_row=latest_row,
        fc_7=fc_7,
        fc_14=fc_14,
        fc_30=fc_30,
        p_7=p_7,
        p_14=p_14,
        p_30=p_30,
        open_pos=open_pos,
        shap_summary=shap_summary,
        model_version=bundle["model_version"],
        safety_buffer_days=float(settings.safety_buffer_days),
    )


def assess_all_medicines_risk(
    session: Session,
    as_of_date: date | None = None,
    *,
    include_shap: bool = False,
) -> dict[str, Any]:
    """Compute unified risk assessments for all medicines in PostgreSQL."""
    settings = get_settings()
    bundle = load_shortage_artifacts()
    data = load_shortage_dataset_from_db(session, as_of_date=as_of_date)
    if data["medicines"].empty or data["inventory_history"].empty or data["demand_history"].empty:
        return {"total": 0, "as_of_date": "", "counts_by_category": {}, "items": []}

    fc_map_7 = {f["medicine_id"]: f for f in forecast_all_medicines(session, horizon_days=7, as_of_date=as_of_date)}
    fc_map_14 = {f["medicine_id"]: f for f in forecast_all_medicines(session, horizon_days=14, as_of_date=as_of_date)}
    fc_map_30 = {f["medicine_id"]: f for f in forecast_all_medicines(session, horizon_days=30, as_of_date=as_of_date)}

    p_map_7 = {r["medicine_id"]: r["shortage_probability"] for r in predict_shortage_batch(session, horizon_days=7, as_of_date=as_of_date)}
    p_map_14 = {r["medicine_id"]: r["shortage_probability"] for r in predict_shortage_batch(session, horizon_days=14, as_of_date=as_of_date)}
    p_map_30 = {r["medicine_id"]: r["shortage_probability"] for r in predict_shortage_batch(session, horizon_days=30, as_of_date=as_of_date)}

    fc_rows = [
        {
            "medicine_id": mid,
            "record_date": pd.Timestamp(fc_map_30[mid]["last_observed_date"]),
            "forecast_demand_7d": fc_map_7[mid]["total_forecasted_demand"],
            "forecast_demand_14d": fc_map_14[mid]["total_forecasted_demand"],
            "forecast_demand_30d": fc_map_30[mid]["total_forecasted_demand"],
        }
        for mid in fc_map_30
    ]
    feat_df = build_shortage_feature_table(
        data, forecast_df=pd.DataFrame(fc_rows), horizons=SHORTAGE_HORIZONS, include_targets=False
    )
    latest_df = (
        feat_df.sort_values(["medicine_id", "record_date"])
        .groupby("medicine_id", as_index=False)
        .tail(1)
    )
    med_lookup = {str(r["medicine_id"]): r for _, r in data["medicines"].iterrows()}

    items: list[dict[str, Any]] = []
    for _, feat_row in latest_df.iterrows():
        mid = str(feat_row["medicine_id"])
        cutoff = pd.Timestamp(feat_row["record_date"]).date()
        open_pos = extract_open_pos_at_cutoff(data["purchase_orders"], mid, cutoff)

        if include_shap:
            try:
                exp = explain_medicine_shortage(session, mid, horizon_days=7, as_of_date=as_of_date, top_k=3)
                shap_sum = {
                    "available": True,
                    "status": "ok",
                    "model_name": exp["model_name"],
                    "model_version": exp["model_version"],
                    "explainer_type": exp["explainer_type"],
                    "horizon_days": 7,
                    "base_value_log_odds": exp["base_value_log_odds"],
                    "predicted_log_odds": exp["predicted_log_odds"],
                    "additivity_error": exp["additivity_error"],
                    "positive_risk_drivers": exp["positive_risk_drivers"],
                    "negative_risk_mitigators": exp["negative_risk_mitigators"],
                    "human_readable_reasons": exp["summary_reasons"],
                }
            except Exception as exc:
                shap_sum = {
                    "available": False,
                    "status": f"unavailable: {type(exc).__name__}",
                    "positive_risk_drivers": [],
                    "negative_risk_mitigators": [],
                    "human_readable_reasons": [],
                }
        else:
            shap_sum = {
                "available": False,
                "status": "deferred_for_batch_speed",
                "positive_risk_drivers": [],
                "negative_risk_mitigators": [],
                "human_readable_reasons": [],
            }

        items.append(
            _assemble_risk_payload(
                med_id=mid,
                med_row=med_lookup[mid],
                feat_row=feat_row,
                fc_7=fc_map_7[mid],
                fc_14=fc_map_14[mid],
                fc_30=fc_map_30[mid],
                p_7=p_map_7.get(mid),
                p_14=p_map_14.get(mid),
                p_30=p_map_30.get(mid),
                open_pos=open_pos,
                shap_summary=shap_sum,
                model_version=bundle["model_version"],
                safety_buffer_days=float(settings.safety_buffer_days),
            )
        )

    severity_rank = {"Critical": 0, "High": 1, "Moderate": 2, "Low": 3}
    items.sort(
        key=lambda x: (
            severity_rank.get(x["overall_risk_category"], 9),
            -(x["shortage_probabilities"]["horizon_7d"] or 0.0),
        )
    )
    counts = {cat: sum(1 for it in items if it["overall_risk_category"] == cat) for cat in severity_rank}
    as_of_str = items[0]["assessment_date"] if items else ""
    return {
        "total": len(items),
        "as_of_date": as_of_str,
        "counts_by_category": counts,
        "items": items,
    }
