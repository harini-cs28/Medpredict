"""Backend Explainable AI service using SHAP TreeExplainer for LightGBM shortage models.

Generates real-time per-medicine SHAP attributions, positive/negative risk
drivers, global feature importance, and data-grounded natural-language reasons.
Never uses hardcoded explanations.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.ml.demand_service import forecast_medicine
from backend.app.ml.shortage_service import load_shortage_artifacts
from ml.evaluation.classification_metrics import classify_risk_level
from ml.evaluation.shap_explainer import FEATURE_LABELS, extract_binary_shap_values
from ml.features.shortage_features import SHORTAGE_HORIZONS, build_shortage_feature_table
from ml.preprocessing.shortage_data import load_shortage_dataset_from_db

_explainer_cache: dict[int, shap.TreeExplainer] = {}


def clear_explainer_cache() -> None:
    """Clear cached TreeExplainer instances."""
    _explainer_cache.clear()


def _format_feature_reason(feature: str, value: float, shap_val: float) -> str:
    """Convert an actual SHAP contribution and feature value into an accurate phrase."""
    label = FEATURE_LABELS.get(feature, feature)
    if shap_val > 0:
        if feature == "stock_to_lead_time_ratio":
            return f"Available stock covers only {value:.2f}x the expected supplier lead time."
        if feature.startswith("forecast_coverage_ratio_"):
            return f"Available stock covers only {value:.2f}x the forecasted horizon demand."
        if feature == "stock_coverage_days":
            return f"Stock coverage is low at {value:.1f} days of demand."
        if feature == "expected_lead_time_days":
            return f"Supplier expected lead time is {value:.1f} days."
        if feature == "historical_shortage_freq_90d":
            return f"Medicine experienced stockouts on {value * 100:.1f}% of the past 90 days."
        if feature in {"supplier_delay_rate", "supplier_avg_delay_days"}:
            if feature == "supplier_delay_rate":
                return f"Historical supplier delay rate is elevated ({value * 100:.1f}%)."
            return f"Recent supplier deliveries averaged {value:.1f} days of delay."
        if feature in {"demand_growth_rate", "recent_demand_trend"}:
            return f"Demand is rising ({label}: {value * 100:+.1f}%)."
        if feature == "demand_volatility":
            return f"Demand volatility is elevated ({value:.2f})."
        if feature == "has_overdue_open_po" and value >= 0.5:
            return "An open replenishment purchase order is currently overdue."
        return f"{label} ({value:.2f}) increases predicted shortage risk."

    # Negative SHAP value -> mitigates / reduces risk
    if feature == "stock_to_lead_time_ratio":
        return f"Available stock covers {value:.2f}x the supplier lead time, providing buffer."
    if feature.startswith("forecast_coverage_ratio_"):
        return f"Available stock covers {value:.2f}x the forecasted horizon demand."
    if feature == "stock_coverage_days":
        return f"Current stock coverage ({value:.1f} days) cushions near-term demand."
    if feature == "incoming_po_quantity" and value > 0:
        return f"Incoming open purchase order ({int(round(value))} units) helps replenish stock."
    if feature == "supplier_delivery_reliability":
        return f"Supplier delivery reliability is strong ({value * 100:.1f}%)."
    if feature == "historical_shortage_freq_90d" and value == 0:
        return "No stockouts occurred in the trailing 90 days."
    return f"{label} ({value:.2f}) reduces predicted shortage risk."


def get_global_shap_importance(
    horizon_days: int = 7,
    *,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Load persisted global SHAP feature importance for a given horizon."""
    if horizon_days not in SHORTAGE_HORIZONS:
        raise ValueError(f"Unsupported horizon_days={horizon_days}. Allowed: {SHORTAGE_HORIZONS}.")
    base_dir = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else get_settings().resolved_ml_artifacts_dir
    )
    manifest_path = base_dir / "latest_shap_summary.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"SHAP summary manifest not found at {manifest_path}. "
            "Run 'python -m ml.evaluation.shap_explainer' first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads((base_dir / manifest["shap_summary_json"]).read_text(encoding="utf-8"))
    return {
        "model_version": summary["model_version"],
        "horizon_days": horizon_days,
        "explainer_type": summary["explainer_type"],
        "additivity_verification": summary["additivity_verification"][str(horizon_days)],
        "features": summary["global_importance_by_horizon"][str(horizon_days)],
        "is_synthetic": True,
    }


def explain_medicine_shortage(
    session: Session,
    medicine_id: str,
    horizon_days: int = 7,
    as_of_date: date | None = None,
    *,
    top_k: int = 5,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute real-time SHAP TreeExplainer explanation for a single medicine."""
    if horizon_days not in SHORTAGE_HORIZONS:
        raise ValueError(f"Unsupported horizon_days={horizon_days}. Allowed: {SHORTAGE_HORIZONS}.")
    if not medicine_id or not str(medicine_id).strip():
        raise ValueError("medicine_id must be a non-empty string.")
    med_id = str(medicine_id).strip()

    settings = get_settings()
    bundle = load_shortage_artifacts(artifacts_dir=artifacts_dir)
    h_bundle = bundle["models_by_horizon"][horizon_days]
    feat_cols: list[str] = h_bundle["feature_columns"]
    lgbm_entry = h_bundle["lightgbm_classifier"]
    lgbm_model = lgbm_entry["model"]

    data = load_shortage_dataset_from_db(session, medicine_id=med_id, as_of_date=as_of_date)
    if data["medicines"].empty or data["inventory_history"].empty or data["demand_history"].empty:
        raise ValueError(f"Insufficient PostgreSQL data for medicine_id='{med_id}'.")

    fc_res = forecast_medicine(
        session,
        med_id,
        horizon_days=horizon_days,
        model_type="lgbm",
        as_of_date=as_of_date,
        include_baseline=False,
        artifacts_dir=artifacts_dir,
    )
    cutoff_date = pd.Timestamp(fc_res["last_observed_date"])
    fc_df = pd.DataFrame(
        [
            {
                "medicine_id": med_id,
                "record_date": cutoff_date,
                f"forecast_demand_{horizon_days}d": float(fc_res["total_forecasted_demand"]),
            }
        ]
    )

    feature_df = build_shortage_feature_table(
        data,
        forecast_df=fc_df,
        horizons=(horizon_days,),
        include_targets=False,
    )
    latest_row = feature_df.sort_values("record_date").iloc[-1]
    X_row = pd.DataFrame([latest_row[feat_cols].to_dict()], columns=feat_cols)

    prob = float(np.clip(lgbm_model.predict_proba(X_row)[0, 1], 0.0, 1.0))
    raw_margin = float(lgbm_model.predict(X_row, raw_score=True)[0])

    if artifacts_dir is None and horizon_days in _explainer_cache:
        explainer = _explainer_cache[horizon_days]
    else:
        explainer = shap.TreeExplainer(lgbm_model)
        if artifacts_dir is None:
            _explainer_cache[horizon_days] = explainer

    sv_2d, base_val = extract_binary_shap_values(explainer, X_row)
    sv = sv_2d[0]

    contributions = []
    for col, s_val in zip(feat_cols, sv):
        f_val = float(X_row.iloc[0][col])
        s_float = float(s_val)
        contributions.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "feature_value": round(f_val, 4),
                "shap_value": round(s_float, 5),
                "abs_shap_value": round(abs(s_float), 5),
                "direction": "increases_risk" if s_float > 0 else ("reduces_risk" if s_float < 0 else "neutral"),
                "reason": _format_feature_reason(col, f_val, s_float),
            }
        )

    contributions.sort(key=lambda c: c["abs_shap_value"], reverse=True)
    positive = [c for c in contributions if c["shap_value"] > 0][:top_k]
    negative = [c for c in contributions if c["shap_value"] < 0][:top_k]

    risk_level = classify_risk_level(
        prob,
        medium_threshold=settings.risk_threshold_medium,
        high_threshold=settings.risk_threshold_high,
        critical_threshold=settings.risk_threshold_critical,
    )

    med_name = str(data["medicines"]["medicine_name"].iloc[0])
    return {
        "medicine_id": med_id,
        "medicine_name": med_name,
        "prediction_date": pd.Timestamp(latest_row["record_date"]).date().isoformat(),
        "horizon_days": horizon_days,
        "shortage_probability": round(prob, 4),
        "risk_level": risk_level,
        "model_name": str(lgbm_entry["model_name"]),
        "model_version": str(h_bundle["model_version"]),
        "explainer_type": "shap.TreeExplainer",
        "base_value_log_odds": round(base_val, 5),
        "predicted_log_odds": round(raw_margin, 5),
        "additivity_error": round(abs(raw_margin - (base_val + float(np.sum(sv)))), 8),
        "positive_risk_drivers": positive,
        "negative_risk_mitigators": negative,
        "all_contributions": contributions,
        "summary_reasons": [c["reason"] for c in positive[:4]],
        "is_synthetic": True,
    }
