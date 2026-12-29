"""Training, chronological evaluation, and artifact persistence for Phase 4 demand forecasting.

Usage (from MedPredict-AI/):
    python -m ml.training.train_demand_forecasting
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.app.core.config import get_settings
from backend.app.database.session import get_session_factory
from ml.evaluation.demand_metrics import compute_wape, evaluate_forecasts
from ml.features.demand_features import (
    DEMAND_FEATURE_COLUMNS,
    MAX_LOOKBACK_DAYS,
    build_demand_features,
    chronological_split,
)
from ml.preprocessing.demand_preprocessing import (
    load_demand_history_from_db,
    preprocess_demand_series,
)
from ml.training.demand_models import LightGBMDemandForecaster, MovingAverageBaseline

MODEL_VERSION = "v1.0.0"
HORIZONS: tuple[int, ...] = (7, 14, 30)
PRIMARY_BASELINE_WINDOW = 14
BASELINE_WINDOWS: tuple[int, ...] = (7, 14, 30)
ORIGIN_STEP_DAYS = 7
RANDOM_STATE = 42


def _build_rolling_origins(
    series_by_med: dict[str, tuple[np.ndarray, np.ndarray]],
    test_start_date: pd.Timestamp,
    horizon_days: int,
    origin_step_days: int = ORIGIN_STEP_DAYS,
) -> tuple[list[np.ndarray], list[pd.Timestamp], list[str], np.ndarray]:
    """Build strictly causal rolling-origin backtest windows within the test period.

    Each origin ``t`` uses ONLY actual demand at dates ``<= t`` and evaluates
    predictions against actual demand at ``t+1 .. t+horizon_days``.
    """
    histories: list[np.ndarray] = []
    origin_dates: list[pd.Timestamp] = []
    med_ids: list[str] = []
    actuals: list[np.ndarray] = []

    sample_dates = next(iter(series_by_med.values()))[0]
    test_indices = np.where(sample_dates >= np.datetime64(test_start_date - pd.Timedelta(days=1)))[0]
    max_origin_idx = len(sample_dates) - 1 - horizon_days
    valid_origins = [idx for idx in test_indices if idx >= MAX_LOOKBACK_DAYS - 1 and idx <= max_origin_idx]
    selected_origins = valid_origins[::origin_step_days]

    for med_id, (dates_arr, values_arr) in sorted(series_by_med.items()):
        for origin_idx in selected_origins:
            histories.append(values_arr[: origin_idx + 1])
            origin_dates.append(pd.Timestamp(dates_arr[origin_idx]))
            med_ids.append(med_id)
            actuals.append(values_arr[origin_idx + 1 : origin_idx + 1 + horizon_days])

    return histories, origin_dates, med_ids, np.vstack(actuals)


def _save_comparison_chart(metrics_report: dict[str, Any], output_path: Path) -> None:
    """Create a clean comparison bar chart of WAPE (%) by horizon."""
    horizons = [str(h) for h in HORIZONS]
    labels = [f"{h}-Day" for h in horizons]
    ma7 = [metrics_report["horizons"][h]["moving_average_7d"]["wape_pct"] for h in horizons]
    ma14 = [metrics_report["horizons"][h]["moving_average_14d"]["wape_pct"] for h in horizons]
    ma30 = [metrics_report["horizons"][h]["moving_average_30d"]["wape_pct"] for h in horizons]
    lgbm_vals = [metrics_report["horizons"][h]["lightgbm_demand_regressor"]["wape_pct"] for h in horizons]

    x = np.arange(len(labels))
    width = 0.20

    fig, ax = plt.subplots(figsize=(9, 5), facecolor="#0f172a")
    ax.set_facecolor("#1e293b")
    ax.bar(x - 1.5 * width, ma7, width, label="MA(7)", color="#64748b")
    ax.bar(x - 0.5 * width, ma14, width, label="MA(14) Baseline", color="#f59e0b")
    ax.bar(x + 0.5 * width, ma30, width, label="MA(30)", color="#94a3b8")
    ax.bar(x + 1.5 * width, lgbm_vals, width, label="LightGBM Regressor", color="#14b8a6")

    ax.set_title("Demand Forecasting WAPE (%) by Horizon — Test Set", color="#f8fafc", fontsize=13, pad=12)
    ax.set_ylabel("WAPE (%) — Lower is Better", color="#cbd5e1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#f8fafc")
    ax.tick_params(axis="y", colors="#cbd5e1")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#cbd5e1")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    for spine in ax.spines.values():
        spine.set_color("#334155")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def train_and_evaluate(
    *,
    test_fraction: float = 0.20,
    val_fraction_within_train: float = 0.15,
    artifacts_dir: Path | None = None,
    version: str = MODEL_VERSION,
) -> dict[str, Any]:
    """Load data from PostgreSQL, train baseline + LightGBM, evaluate, and save artifacts."""
    settings = get_settings()
    out_dir = Path(artifacts_dir) if artifacts_dir is not None else settings.resolved_ml_artifacts_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step A: Read-only data extraction from PostgreSQL
    session_factory = get_session_factory()
    with session_factory() as session:
        raw_df = load_demand_history_from_db(session)

    if raw_df.empty:
        raise RuntimeError("No demand_history rows found in PostgreSQL. Run Phase 3 seeding first.")

    clean_df, prep_summary = preprocess_demand_series(raw_df, fill_missing_dates=True)

    # Step B: Leak-free feature engineering & chronological split
    # Determine global split date on clean series first, then fit medicine encoder on train only.
    raw_train, raw_test, test_start = chronological_split(clean_df, test_fraction=test_fraction)
    train_end = raw_train["record_date"].max()
    test_end = raw_test["record_date"].max()

    # Build features on full chronologically sorted series (strictly backward shift >= 1 day,
    # zero future leakage) using encoder fitted ONLY on training medicine IDs.
    from ml.features.demand_features import fit_medicine_encoder

    med_encoder = fit_medicine_encoder(raw_train["medicine_id"].unique().tolist())
    feat_df, _ = build_demand_features(clean_df, medicine_to_code=med_encoder, drop_na_lags=True)

    train_feat = feat_df[feat_df["record_date"] < test_start].sort_values(
        ["medicine_id", "record_date"]
    ).reset_index(drop=True)
    test_feat = feat_df[feat_df["record_date"] >= test_start].sort_values(
        ["medicine_id", "record_date"]
    ).reset_index(drop=True)

    # Internal chronological train/validation split strictly inside training period for early stopping
    fit_df, val_df, val_start = chronological_split(
        train_feat, test_fraction=val_fraction_within_train
    )

    hyperparams = {
        "objective": "regression",
        "metric": "rmse",
        "n_estimators": 1200,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }

    # Step D: Train LightGBM with chronological early stopping
    es_model = lgb.LGBMRegressor(**hyperparams)
    es_model.fit(
        fit_df[DEMAND_FEATURE_COLUMNS],
        fit_df["requested_quantity"],
        eval_set=[(val_df[DEMAND_FEATURE_COLUMNS], val_df["requested_quantity"])],
        categorical_feature=["medicine_code"],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    best_iter = int(es_model.best_iteration_ or 200)
    val_preds = np.clip(es_model.predict(val_df[DEMAND_FEATURE_COLUMNS]), 0.0, None)
    val_metrics = evaluate_forecasts(val_df["requested_quantity"].to_numpy(), val_preds)

    # Refit on 100% of training period (< test_start) using early-stopped tree count
    final_params = dict(hyperparams)
    final_params["n_estimators"] = best_iter
    final_model = lgb.LGBMRegressor(**final_params)
    final_model.fit(
        train_feat[DEMAND_FEATURE_COLUMNS],
        train_feat["requested_quantity"],
        categorical_feature=["medicine_code"],
    )

    forecaster = LightGBMDemandForecaster(
        model=final_model,
        medicine_to_code=med_encoder,
        feature_columns=DEMAND_FEATURE_COLUMNS,
        version=version,
    )

    # Step C & E: Evaluate 1-step-ahead + multi-step horizons (7, 14, 30 days) on untouched test set
    one_step_lgbm_preds = forecaster.predict_matrix(test_feat)
    one_step_actuals = test_feat["requested_quantity"].to_numpy(dtype=float)
    one_step_ma14_preds = test_feat["rolling_mean_14"].to_numpy(dtype=float)

    series_by_med: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for med_id, grp in clean_df.groupby("medicine_id", sort=True):
        grp_s = grp.sort_values("record_date")
        series_by_med[str(med_id)] = (
            grp_s["record_date"].to_numpy(dtype="datetime64[ns]"),
            grp_s["requested_quantity"].to_numpy(dtype=float),
        )

    horizon_results: dict[str, Any] = {}
    baselines = {w: MovingAverageBaseline(window=w) for w in BASELINE_WINDOWS}

    for h in HORIZONS:
        histories, origin_dates, med_ids, actual_mat = _build_rolling_origins(
            series_by_med, test_start, horizon_days=h, origin_step_days=ORIGIN_STEP_DAYS
        )
        y_true_flat = actual_mat.ravel()
        lgbm_mat = forecaster.predict_batch_horizons(histories, origin_dates, med_ids, horizon_days=h)
        lgbm_flat = lgbm_mat.ravel()

        h_entry: dict[str, Any] = {
            "horizon_days": h,
            "n_rolling_origins": int(len(set(origin_dates))),
            "n_series_windows": int(len(histories)),
            "origin_step_days": ORIGIN_STEP_DAYS,
            "lightgbm_demand_regressor": evaluate_forecasts(y_true_flat, lgbm_flat),
        }
        ma_mats: dict[int, np.ndarray] = {}
        for w, bl in baselines.items():
            mat = np.vstack([bl.predict_array(hist, h) for hist in histories])
            ma_mats[w] = mat
            h_entry[bl.name] = evaluate_forecasts(y_true_flat, mat.ravel())

        # Honest per-medicine WAPE comparison against primary MA(14) baseline
        primary_key = f"moving_average_{PRIMARY_BASELINE_WINDOW}d"
        primary_mat = ma_mats[PRIMARY_BASELINE_WINDOW]
        lgbm_wins = 0
        med_wape_diffs: list[float] = []
        unique_meds = sorted(set(med_ids))
        med_arr = np.array(med_ids)
        for mid in unique_meds:
            mask = med_arr == mid
            w_lgbm = compute_wape(actual_mat[mask].ravel(), lgbm_mat[mask].ravel())
            w_ma = compute_wape(actual_mat[mask].ravel(), primary_mat[mask].ravel())
            if not (np.isnan(w_lgbm) or np.isnan(w_ma)):
                if w_lgbm < w_ma:
                    lgbm_wins += 1
                med_wape_diffs.append(w_lgbm - w_ma)

        lgbm_m = h_entry["lightgbm_demand_regressor"]
        ma_m = h_entry[primary_key]
        h_entry["comparison_vs_ma14"] = {
            "baseline_model": primary_key,
            "mae_diff_lgbm_minus_baseline": round(lgbm_m["mae"] - ma_m["mae"], 4),
            "rmse_diff_lgbm_minus_baseline": round(lgbm_m["rmse"] - ma_m["rmse"], 4),
            "wape_diff_lgbm_minus_baseline": round(lgbm_m["wape"] - ma_m["wape"], 4),
            "lgbm_beats_baseline_mae": bool(lgbm_m["mae"] < ma_m["mae"]),
            "lgbm_beats_baseline_rmse": bool(lgbm_m["rmse"] < ma_m["rmse"]),
            "lgbm_beats_baseline_wape": bool(lgbm_m["wape"] < ma_m["wape"]),
            "medicines_where_lgbm_beats_baseline": int(lgbm_wins),
            "total_medicines_evaluated": int(len(unique_meds)),
            "median_wape_diff": round(float(np.median(med_wape_diffs)), 4) if med_wape_diffs else None,
        }
        horizon_results[str(h)] = h_entry

    # Feature importance (gain) from final LightGBM model
    gain_imp = final_model.booster_.feature_importance(importance_type="gain")
    total_gain = float(np.sum(gain_imp)) or 1.0
    feature_importance = sorted(
        [
            {"feature": col, "gain": round(float(g), 2), "share": round(float(g / total_gain), 4)}
            for col, g in zip(DEMAND_FEATURE_COLUMNS, gain_imp)
        ],
        key=lambda x: x["gain"],
        reverse=True,
    )

    # Step F: Persist versioned Joblib artifacts & JSON metadata
    lgbm_artifact_name = f"demand_forecaster_lgbm_{version}.joblib"
    ma_artifact_name = f"demand_baseline_ma{PRIMARY_BASELINE_WINDOW}_{version}.joblib"
    metrics_artifact_name = f"demand_forecast_metrics_{version}.json"
    chart_artifact_name = f"demand_forecast_comparison_{version}.png"

    joblib.dump(
        {
            "model_name": forecaster.name,
            "model_version": version,
            "model": final_model,
            "medicine_to_code": med_encoder,
            "feature_columns": DEMAND_FEATURE_COLUMNS,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "train_end_date": train_end.date().isoformat(),
            "is_synthetic": True,
        },
        out_dir / lgbm_artifact_name,
    )
    joblib.dump(
        {
            "model_name": baselines[PRIMARY_BASELINE_WINDOW].name,
            "model_version": version,
            "baseline": baselines[PRIMARY_BASELINE_WINDOW],
            "window": PRIMARY_BASELINE_WINDOW,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "is_synthetic": True,
        },
        out_dir / ma_artifact_name,
    )

    metrics_report: dict[str, Any] = {
        "task": "demand_forecasting",
        "target_column": "requested_quantity",
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_synthetic": True,
        "disclaimer": (
            "Trained and evaluated exclusively on 100% synthetic pharmacy simulation data. "
            "Not clinically validated and does not represent real hospital demand."
        ),
        "data_source": "postgresql.demand_history (read-only)",
        "preprocessing_summary": prep_summary,
        "split": {
            "strategy": "chronological_by_calendar_date",
            "test_fraction": test_fraction,
            "train_start_date": raw_train["record_date"].min().date().isoformat(),
            "train_end_date": train_end.date().isoformat(),
            "train_feature_rows": int(len(train_feat)),
            "internal_val_start_date": val_start.date().isoformat(),
            "internal_val_rows": int(len(val_df)),
            "test_start_date": test_start.date().isoformat(),
            "test_end_date": test_end.date().isoformat(),
            "test_feature_rows": int(len(test_feat)),
            "warmup_rows_dropped_lag30": int(len(clean_df) - len(feat_df)),
        },
        "feature_names": DEMAND_FEATURE_COLUMNS,
        "lightgbm_hyperparameters": {**final_params, "best_iteration_early_stop": best_iter},
        "internal_validation_1step_lgbm": val_metrics,
        "test_1step_ahead": {
            "lightgbm_demand_regressor": evaluate_forecasts(one_step_actuals, one_step_lgbm_preds),
            "moving_average_14d": evaluate_forecasts(one_step_actuals, one_step_ma14_preds),
        },
        "horizons": horizon_results,
        "feature_importance_gain": feature_importance,
        "artifacts": {
            "lightgbm_model": lgbm_artifact_name,
            "baseline_model": ma_artifact_name,
            "metrics_json": metrics_artifact_name,
            "comparison_chart": chart_artifact_name,
        },
    }

    (out_dir / metrics_artifact_name).write_text(
        json.dumps(metrics_report, indent=2), encoding="utf-8"
    )
    (out_dir / "latest_demand_model.json").write_text(
        json.dumps(
            {
                "model_version": version,
                "lightgbm_model": lgbm_artifact_name,
                "baseline_model": ma_artifact_name,
                "metrics_json": metrics_artifact_name,
                "comparison_chart": chart_artifact_name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _save_comparison_chart(metrics_report, out_dir / chart_artifact_name)

    return metrics_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate MedPredict AI demand forecasting models.")
    parser.add_argument("--version", type=str, default=MODEL_VERSION, help="Model artifact version label.")
    parser.add_argument("--test-fraction", type=float, default=0.20, help="Chronological test fraction.")
    args = parser.parse_args()

    report = train_and_evaluate(test_fraction=args.test_fraction, version=args.version)
    print(json.dumps({
        "model_version": report["model_version"],
        "split": report["split"],
        "internal_validation_1step_lgbm": report["internal_validation_1step_lgbm"],
        "test_1step_ahead": report["test_1step_ahead"],
        "horizons": report["horizons"],
        "artifacts": report["artifacts"],
    }, indent=2))


if __name__ == "__main__":
    main()
