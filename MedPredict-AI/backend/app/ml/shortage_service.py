"""Backend inference service for early medicine shortage classification.

Supports single-medicine and batch (all medicines) predictions for 7, 14, and
30 day horizons using persisted versioned Joblib models and Phase 4 demand
forecasts. Read-only: does NOT write predictions to PostgreSQL until the
inference pipeline is verified.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.ml.demand_service import forecast_all_medicines, forecast_medicine
from ml.evaluation.classification_metrics import classify_risk_level
from ml.features.shortage_features import SHORTAGE_HORIZONS, build_shortage_feature_table
from ml.preprocessing.shortage_data import load_shortage_dataset_from_db

SUPPORTED_SHORTAGE_MODELS: tuple[str, ...] = ("lgbm", "logreg")

_shortage_cache: dict[str, Any] | None = None


def clear_shortage_model_cache() -> None:
    """Clear in-process cached shortage classifier artifacts."""
    global _shortage_cache
    _shortage_cache = None


def _resolve_artifacts_dir(artifacts_dir: Path | None = None) -> Path:
    return Path(artifacts_dir) if artifacts_dir is not None else get_settings().resolved_ml_artifacts_dir


def load_shortage_artifacts(
    artifacts_dir: Path | None = None,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Load latest versioned shortage classifier artifacts for horizons 7, 14, and 30."""
    global _shortage_cache
    if use_cache and artifacts_dir is None and _shortage_cache is not None:
        return _shortage_cache

    base_dir = _resolve_artifacts_dir(artifacts_dir)
    manifest_path = base_dir / "latest_shortage_model.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Shortage model manifest not found at {manifest_path}. "
            "Run 'python -m ml.training.train_shortage_classification' first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models_by_horizon: dict[int, dict[str, Any]] = {}
    for h_str, fname in manifest["models_by_horizon"].items():
        fpath = base_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing shortage model artifact: {fpath}")
        models_by_horizon[int(h_str)] = joblib.load(fpath)

    metrics_path = base_dir / manifest["metrics_json"]
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing shortage metrics artifact: {metrics_path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    loaded = {
        "manifest": manifest,
        "model_version": manifest["model_version"],
        "models_by_horizon": models_by_horizon,
        "metrics": metrics,
    }
    if use_cache and artifacts_dir is None:
        _shortage_cache = loaded
    return loaded


def get_shortage_model_metadata(artifacts_dir: Path | None = None) -> dict[str, Any]:
    """Return actual persisted shortage classifier evaluation metrics and metadata."""
    return dict(load_shortage_artifacts(artifacts_dir=artifacts_dir)["metrics"])


def _validate_request(horizon_days: int, model_type: str) -> None:
    if horizon_days not in SHORTAGE_HORIZONS:
        raise ValueError(
            f"Unsupported horizon_days={horizon_days}. Allowed values: {SHORTAGE_HORIZONS}."
        )
    if model_type not in SUPPORTED_SHORTAGE_MODELS:
        raise ValueError(
            f"Unsupported model_type={model_type!r}. Allowed values: {SUPPORTED_SHORTAGE_MODELS}."
        )


def _predict_from_row(
    row: pd.Series,
    h_bundle: dict[str, Any],
    horizon_days: int,
    model_type: str,
    med_name: str,
) -> dict[str, Any]:
    settings = get_settings()
    feat_cols: list[str] = h_bundle["feature_columns"]
    X_row = pd.DataFrame([row[feat_cols].to_dict()], columns=feat_cols)

    if model_type == "lgbm":
        entry = h_bundle["lightgbm_classifier"]
        prob = float(entry["model"].predict_proba(X_row)[0, 1])
    else:
        entry = h_bundle["logistic_regression"]
        prob = float(entry["pipeline"].predict_proba(X_row)[0, 1])

    prob = float(np.clip(prob, 0.0, 1.0))
    threshold = float(entry["decision_threshold"])
    risk_level = classify_risk_level(
        prob,
        medium_threshold=settings.risk_threshold_medium,
        high_threshold=settings.risk_threshold_high,
        critical_threshold=settings.risk_threshold_critical,
    )

    return {
        "medicine_id": str(row["medicine_id"]),
        "medicine_name": med_name,
        "prediction_date": pd.Timestamp(row["record_date"]).date().isoformat(),
        "horizon_days": int(horizon_days),
        "shortage_probability": round(prob, 4),
        "predicted_shortage": bool(prob >= threshold),
        "decision_threshold": round(threshold, 2),
        "risk_level": risk_level,
        "stock_coverage_days": round(float(row["stock_coverage_days"]), 2),
        "expected_lead_time_days": round(float(row["expected_lead_time_days"]), 2),
        "available_stock": int(round(float(row["available_stock"]))),
        "incoming_po_quantity": int(round(float(row["incoming_po_quantity"]))),
        "forecasted_demand": round(float(row[f"forecast_demand_{horizon_days}d"]), 2),
        "model_name": str(entry["model_name"]),
        "model_version": str(h_bundle["model_version"]),
        "calibration_note": (
            "Synthetic model probabilities; consult evaluated Brier/ECE metrics before "
            "treating values as calibrated real-world probabilities."
        ),
        "is_synthetic": True,
    }


def predict_shortage_for_medicine(
    session: Session,
    medicine_id: str,
    horizon_days: int = 7,
    model_type: str = "lgbm",
    as_of_date: date | None = None,
    *,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate a single-medicine early shortage prediction using live PostgreSQL state."""
    _validate_request(horizon_days, model_type)
    if not medicine_id or not str(medicine_id).strip():
        raise ValueError("medicine_id must be a non-empty string.")
    med_id = str(medicine_id).strip()

    bundle = load_shortage_artifacts(artifacts_dir=artifacts_dir)
    h_bundle = bundle["models_by_horizon"][horizon_days]

    data = load_shortage_dataset_from_db(session, medicine_id=med_id, as_of_date=as_of_date)
    if data["medicines"].empty or data["inventory_history"].empty or data["demand_history"].empty:
        raise ValueError(f"Insufficient PostgreSQL data for medicine_id='{med_id}'.")

    # Fetch Phase 4 demand forecast for cutoff date
    fc_res = forecast_medicine(
        session, med_id, horizon_days=horizon_days, model_type="lgbm", as_of_date=as_of_date, include_baseline=False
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
    med_name = str(data["medicines"]["medicine_name"].iloc[0])
    return _predict_from_row(latest_row, h_bundle, horizon_days, model_type, med_name)


def predict_shortage_batch(
    session: Session,
    horizon_days: int = 7,
    model_type: str = "lgbm",
    as_of_date: date | None = None,
    *,
    artifacts_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Generate early shortage predictions for all medicines in PostgreSQL."""
    _validate_request(horizon_days, model_type)
    bundle = load_shortage_artifacts(artifacts_dir=artifacts_dir)
    h_bundle = bundle["models_by_horizon"][horizon_days]

    data = load_shortage_dataset_from_db(session, as_of_date=as_of_date)
    if data["medicines"].empty or data["inventory_history"].empty or data["demand_history"].empty:
        return []

    fc_list = forecast_all_medicines(
        session, horizon_days=horizon_days, model_type="lgbm", as_of_date=as_of_date
    )
    fc_df = pd.DataFrame(
        [
            {
                "medicine_id": f["medicine_id"],
                "record_date": pd.Timestamp(f["last_observed_date"]),
                f"forecast_demand_{horizon_days}d": float(f["total_forecasted_demand"]),
            }
            for f in fc_list
        ]
    )

    feature_df = build_shortage_feature_table(
        data,
        forecast_df=fc_df,
        horizons=(horizon_days,),
        include_targets=False,
    )
    latest_rows = (
        feature_df.sort_values(["medicine_id", "record_date"])
        .groupby("medicine_id", as_index=False)
        .tail(1)
        .sort_values("medicine_id")
    )
    name_map = dict(zip(data["medicines"]["medicine_id"], data["medicines"]["medicine_name"]))

    results = [
        _predict_from_row(
            row,
            h_bundle,
            horizon_days,
            model_type,
            str(name_map.get(str(row["medicine_id"]), str(row["medicine_id"]))),
        )
        for _, row in latest_rows.iterrows()
    ]
    results.sort(key=lambda r: r["shortage_probability"], reverse=True)
    return results
