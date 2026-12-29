"""Backend inference service for loading demand forecasting artifacts and serving predictions.

Strictly read-only against PostgreSQL. Validates inputs before forecasting and
never fabricates metrics or predictions when trained artifacts are absent.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from ml.preprocessing.demand_preprocessing import (
    load_demand_history_from_db,
    preprocess_demand_series,
)
from ml.training.demand_models import LightGBMDemandForecaster, MovingAverageBaseline

SUPPORTED_HORIZONS: tuple[int, ...] = (7, 14, 30)
SUPPORTED_MODEL_TYPES: tuple[str, ...] = ("lgbm", "ma14")

_artifact_cache: dict[str, Any] | None = None


def clear_demand_model_cache() -> None:
    """Clear in-process cached demand forecasting artifacts."""
    global _artifact_cache
    _artifact_cache = None


def _resolve_artifacts_dir(artifacts_dir: Path | None = None) -> Path:
    return Path(artifacts_dir) if artifacts_dir is not None else get_settings().resolved_ml_artifacts_dir


def load_demand_artifacts(
    artifacts_dir: Path | None = None,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Load latest versioned LightGBM and Moving Average demand artifacts."""
    global _artifact_cache
    if use_cache and artifacts_dir is None and _artifact_cache is not None:
        return _artifact_cache

    base_dir = _resolve_artifacts_dir(artifacts_dir)
    manifest_path = base_dir / "latest_demand_model.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Demand forecasting manifest not found at {manifest_path}. "
            "Run 'python -m ml.training.train_demand_forecasting' first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lgbm_path = base_dir / manifest["lightgbm_model"]
    ma_path = base_dir / manifest["baseline_model"]
    metrics_path = base_dir / manifest["metrics_json"]

    for p in (lgbm_path, ma_path, metrics_path):
        if not p.exists():
            raise FileNotFoundError(f"Expected demand model artifact missing: {p}")

    lgbm_bundle = joblib.load(lgbm_path)
    ma_bundle = joblib.load(ma_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    forecaster = LightGBMDemandForecaster(
        model=lgbm_bundle["model"],
        medicine_to_code=lgbm_bundle["medicine_to_code"],
        feature_columns=lgbm_bundle["feature_columns"],
        version=lgbm_bundle["model_version"],
    )
    baseline: MovingAverageBaseline = ma_bundle["baseline"]

    loaded = {
        "manifest": manifest,
        "model_version": manifest["model_version"],
        "forecaster": forecaster,
        "baseline": baseline,
        "metrics": metrics,
    }
    if use_cache and artifacts_dir is None:
        _artifact_cache = loaded
    return loaded


def get_demand_model_metadata(artifacts_dir: Path | None = None) -> dict[str, Any]:
    """Return persisted training metadata and evaluation metrics."""
    bundle = load_demand_artifacts(artifacts_dir=artifacts_dir)
    return dict(bundle["metrics"])


def _validate_request(horizon_days: int, model_type: str) -> None:
    if horizon_days not in SUPPORTED_HORIZONS:
        raise ValueError(
            f"Unsupported horizon_days={horizon_days}. Allowed values: {SUPPORTED_HORIZONS}."
        )
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type={model_type!r}. Allowed values: {SUPPORTED_MODEL_TYPES}."
        )


def forecast_medicine(
    session: Session,
    medicine_id: str,
    horizon_days: int = 7,
    model_type: str = "lgbm",
    as_of_date: date | None = None,
    *,
    include_baseline: bool = True,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate daily demand forecast for a single medicine from PostgreSQL history."""
    _validate_request(horizon_days, model_type)
    if not medicine_id or not str(medicine_id).strip():
        raise ValueError("medicine_id must be a non-empty string.")
    med_id = str(medicine_id).strip()

    bundle = load_demand_artifacts(artifacts_dir=artifacts_dir)
    raw_df = load_demand_history_from_db(session, medicine_id=med_id, as_of_date=as_of_date)
    if raw_df.empty:
        raise ValueError(f"No demand history found for medicine_id='{med_id}'.")

    clean_df, prep_summary = preprocess_demand_series(raw_df, fill_missing_dates=True)
    history_vals = clean_df["requested_quantity"].to_numpy(dtype=float)
    last_date = clean_df["record_date"].max().date()
    med_name = str(clean_df["medicine_name"].iloc[0]) if "medicine_name" in clean_df.columns else med_id
    category = str(clean_df["category"].iloc[0]) if "category" in clean_df.columns else ""

    forecaster: LightGBMDemandForecaster = bundle["forecaster"]
    baseline: MovingAverageBaseline = bundle["baseline"]

    if model_type == "lgbm":
        daily_preds = forecaster.predict_horizon(history_vals, last_date, horizon_days, med_id)
        active_model_name = forecaster.name
    else:
        daily_preds = baseline.predict_horizon(history_vals, last_date, horizon_days)
        active_model_name = baseline.name

    total_forecast = round(sum(p["predicted_demand"] for p in daily_preds), 2)
    avg_forecast = round(total_forecast / horizon_days, 2)

    result: dict[str, Any] = {
        "medicine_id": med_id,
        "medicine_name": med_name,
        "category": category,
        "model_name": active_model_name,
        "model_version": bundle["model_version"],
        "horizon_days": horizon_days,
        "last_observed_date": last_date.isoformat(),
        "history_days_used": int(len(history_vals)),
        "missing_dates_filled": int(prep_summary["missing_dates_filled"]),
        "total_forecasted_demand": total_forecast,
        "avg_daily_forecast": avg_forecast,
        "daily_forecasts": daily_preds,
        "is_synthetic": True,
    }

    if include_baseline:
        bl_preds = baseline.predict_horizon(history_vals, last_date, horizon_days)
        bl_total = round(sum(p["predicted_demand"] for p in bl_preds), 2)
        result["baseline_comparison"] = {
            "model_name": baseline.name,
            "total_forecasted_demand": bl_total,
            "avg_daily_forecast": round(bl_total / horizon_days, 2),
            "daily_forecasts": bl_preds,
        }

    return result


def forecast_all_medicines(
    session: Session,
    horizon_days: int = 7,
    model_type: str = "lgbm",
    as_of_date: date | None = None,
    *,
    artifacts_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Generate daily demand forecasts for all medicines present in PostgreSQL."""
    _validate_request(horizon_days, model_type)
    bundle = load_demand_artifacts(artifacts_dir=artifacts_dir)
    raw_df = load_demand_history_from_db(session, as_of_date=as_of_date)
    if raw_df.empty:
        return []

    clean_df, _ = preprocess_demand_series(raw_df, fill_missing_dates=True)
    forecaster: LightGBMDemandForecaster = bundle["forecaster"]
    baseline: MovingAverageBaseline = bundle["baseline"]

    histories = []
    origin_dates = []
    med_ids = []
    meta_rows = []

    for med_id, grp in clean_df.groupby("medicine_id", sort=True):
        grp_s = grp.sort_values("record_date")
        histories.append(grp_s["requested_quantity"].to_numpy(dtype=float))
        origin_dates.append(grp_s["record_date"].max())
        med_ids.append(str(med_id))
        meta_rows.append(
            {
                "medicine_name": str(grp_s["medicine_name"].iloc[0]),
                "category": str(grp_s["category"].iloc[0]),
                "history_days_used": int(len(grp_s)),
            }
        )

    if model_type == "lgbm":
        pred_mat = forecaster.predict_batch_horizons(histories, origin_dates, med_ids, horizon_days)
        active_model_name = forecaster.name
    else:
        pred_mat = np.vstack([baseline.predict_array(h, horizon_days) for h in histories])
        active_model_name = baseline.name

    results: list[dict[str, Any]] = []
    for idx, med_id in enumerate(med_ids):
        last_dt = origin_dates[idx].date()
        daily = [
            {
                "date": (last_dt + timedelta(days=step)).isoformat(),
                "day_ahead": step,
                "predicted_demand": round(float(pred_mat[idx, step - 1]), 3),
            }
            for step in range(1, horizon_days + 1)
        ]
        total_f = round(float(sum(d["predicted_demand"] for d in daily)), 2)
        results.append(
            {
                "medicine_id": med_id,
                "medicine_name": meta_rows[idx]["medicine_name"],
                "category": meta_rows[idx]["category"],
                "model_name": active_model_name,
                "model_version": bundle["model_version"],
                "horizon_days": horizon_days,
                "last_observed_date": last_dt.isoformat(),
                "history_days_used": meta_rows[idx]["history_days_used"],
                "total_forecasted_demand": total_f,
                "avg_daily_forecast": round(total_f / horizon_days, 2),
                "daily_forecasts": daily,
                "is_synthetic": True,
            }
        )
    return results
