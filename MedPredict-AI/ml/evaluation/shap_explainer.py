"""Global SHAP TreeExplainer analysis and probability calibration evaluation (Phase 6).

Computes exact TreeExplainer SHAP values on held-out chronological test sets
for all 3 shortage prediction horizons (7, 14, 30 days), verifies SHAP
additivity, generates calibration and SHAP summary plots, and persists
versioned artifacts in ``ml/artifacts/``.

Usage (from MedPredict-AI/):
    python -m ml.evaluation.shap_explainer
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.app.core.config import get_settings
from backend.app.database.session import get_session_factory
from ml.features.shortage_features import (
    SHORTAGE_HORIZONS,
    build_expanding_window_forecasts,
    build_shortage_feature_table,
    purged_chronological_split,
)
from ml.preprocessing.shortage_data import load_shortage_dataset_from_db
from ml.training.train_shortage_classification import (
    RANDOM_STATE,
    TEST_START_DATE,
    TRAIN_START_DATE,
    VAL_START_DATE,
)

FEATURE_LABELS: dict[str, str] = {
    "available_stock": "Available stock",
    "stock_coverage_days": "Stock coverage (days)",
    "avg_demand_7": "7-day average demand",
    "avg_demand_14": "14-day average demand",
    "avg_demand_30": "30-day average demand",
    "demand_growth_rate": "Demand growth rate (7d vs 30d)",
    "demand_volatility": "Demand volatility (14d)",
    "recent_demand_trend": "Recent demand trend (7d vs 14d)",
    "expected_lead_time_days": "Expected supplier lead time (days)",
    "supplier_missing": "Missing supplier metadata",
    "supplier_delay_rate": "Historical supplier delay rate",
    "supplier_delivery_reliability": "Supplier delivery reliability",
    "supplier_avg_delay_days": "Supplier average delay (days)",
    "historical_shortage_freq_90d": "Historical shortage frequency (90d)",
    "incoming_po_quantity": "Incoming open PO quantity",
    "has_overdue_open_po": "Overdue open purchase order",
    "days_since_last_receipt": "Days since last stock receipt",
    "stock_to_lead_time_ratio": "Stock-to-lead-time ratio",
    "inventory_position_coverage_days": "Inventory position coverage (days)",
    "is_critical": "Critical medicine flag",
    "day_of_week": "Day of week",
    "month": "Calendar month",
    "forecast_demand_7d": "Forecasted 7-day demand",
    "forecast_demand_14d": "Forecasted 14-day demand",
    "forecast_demand_30d": "Forecasted 30-day demand",
    "forecast_coverage_ratio_7d": "Stock / 7-day forecast ratio",
    "forecast_coverage_ratio_14d": "Stock / 14-day forecast ratio",
    "forecast_coverage_ratio_30d": "Stock / 30-day forecast ratio",
}


def extract_binary_shap_values(
    explainer: shap.TreeExplainer, X: pd.DataFrame
) -> tuple[np.ndarray, float]:
    """Return ``(shap_values_2d, expected_value)`` for positive class (class 1)."""
    raw_shap = explainer.shap_values(X)
    if isinstance(raw_shap, list):
        sv = np.asarray(raw_shap[1], dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)
        sv = arr[:, :, 1] if arr.ndim == 3 else arr

    exp_val = explainer.expected_value
    if isinstance(exp_val, (list, np.ndarray)):
        ev_arr = np.asarray(exp_val, dtype=float).ravel()
        base = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        base = float(exp_val)

    return sv, base


def _save_shap_bar_chart(
    global_by_horizon: dict[str, list[dict[str, Any]]],
    output_path: Path,
) -> None:
    """Plot top 12 global SHAP mean(|SHAP|) features for the 7-day & 30-day models."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="#0f172a")
    for ax, h_str in zip(axes, ("7", "30")):
        top = list(reversed(global_by_horizon[h_str][:12]))
        names = [FEATURE_LABELS.get(item["feature"], item["feature"]) for item in top]
        vals = [item["mean_abs_shap"] for item in top]

        ax.set_facecolor("#1e293b")
        ax.barh(names, vals, color="#14b8a6")
        ax.set_title(f"{h_str}-Day Horizon: Top SHAP Features", color="#f8fafc", fontsize=11)
        ax.set_xlabel("Mean |SHAP value| (log-odds impact)", color="#cbd5e1", fontsize=9)
        ax.tick_params(axis="both", colors="#e2e8f0", labelsize=8.5)
        ax.grid(axis="x", linestyle="--", alpha=0.25, color="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def _save_calibration_chart(metrics_data: dict[str, Any], output_path: Path) -> None:
    """Plot reliability diagrams (predicted vs observed rate) across horizons."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), facecolor="#0f172a")
    for ax, h_str in zip(axes, ("7", "14", "30")):
        hr = metrics_data["horizons"][h_str]
        lr_bins = hr["logistic_regression"]["test_tuned_threshold"]["calibration_bins"]
        lgb_bins = hr["lightgbm_classifier"]["test_tuned_threshold"]["calibration_bins"]

        ax.set_facecolor("#1e293b")
        ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Perfect")
        ax.plot(
            [b["mean_predicted_prob"] for b in lr_bins],
            [b["observed_positive_rate"] for b in lr_bins],
            marker="o",
            color="#38bdf8",
            linewidth=2,
            label=f"LogReg (ECE={hr['logistic_regression']['test_tuned_threshold']['ece']:.3f})",
        )
        ax.plot(
            [b["mean_predicted_prob"] for b in lgb_bins],
            [b["observed_positive_rate"] for b in lgb_bins],
            marker="s",
            color="#14b8a6",
            linewidth=2,
            label=f"LightGBM (ECE={hr['lightgbm_classifier']['test_tuned_threshold']['ece']:.3f})",
        )
        ax.set_title(f"{h_str}-Day Calibration Curve", color="#f8fafc", fontsize=11)
        ax.set_xlabel("Mean Predicted Probability", color="#cbd5e1", fontsize=9)
        ax.set_ylabel("Observed Shortage Rate", color="#cbd5e1", fontsize=9)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.25, color="#cbd5e1")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_shap_and_calibration_analysis(
    *,
    artifacts_dir: Path | None = None,
    sample_size: int = 1500,
) -> dict[str, Any]:
    """Compute global SHAP summaries on test splits and save Phase 6 artifacts."""
    settings = get_settings()
    out_dir = Path(artifacts_dir) if artifacts_dir is not None else settings.resolved_ml_artifacts_dir
    manifest_path = out_dir / "latest_shortage_model.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Shortage manifest not found at {manifest_path}. Run Phase 5 training first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    version = manifest["model_version"]
    metrics_data = json.loads((out_dir / manifest["metrics_json"]).read_text(encoding="utf-8"))

    session_factory = get_session_factory()
    with session_factory() as session:
        data = load_shortage_dataset_from_db(session)

    forecast_df = build_expanding_window_forecasts(
        data["demand_history"],
        warmup_days=180,
        block_days=60,
        horizons=SHORTAGE_HORIZONS,
        random_state=RANDOM_STATE,
    )
    feature_table = build_shortage_feature_table(
        data,
        forecast_df=forecast_df,
        horizons=SHORTAGE_HORIZONS,
        include_targets=True,
    )

    global_by_horizon: dict[str, list[dict[str, Any]]] = {}
    additivity_checks: dict[str, dict[str, Any]] = {}

    for h in SHORTAGE_HORIZONS:
        h_str = str(h)
        h_bundle = joblib.load(out_dir / manifest["models_by_horizon"][h_str])
        feat_cols: list[str] = h_bundle["feature_columns"]
        lgbm_model = h_bundle["lightgbm_classifier"]["model"]

        _, _, test_df = purged_chronological_split(
            feature_table,
            horizon_days=h,
            train_start_date=TRAIN_START_DATE,
            val_start_date=VAL_START_DATE,
            test_start_date=TEST_START_DATE,
        )

        # Evenly spaced deterministic sample across the test period
        if len(test_df) > sample_size:
            idx = np.linspace(0, len(test_df) - 1, sample_size, dtype=int)
            X_sample = test_df.iloc[idx][feat_cols].reset_index(drop=True)
        else:
            X_sample = test_df[feat_cols].reset_index(drop=True)

        explainer = shap.TreeExplainer(lgbm_model)
        sv, base_val = extract_binary_shap_values(explainer, X_sample)

        # Verify SHAP additivity against LightGBM raw log-odds margin
        raw_margin = np.asarray(lgbm_model.predict(X_sample, raw_score=True), dtype=float)
        reconstructed = base_val + sv.sum(axis=1)
        max_abs_err = float(np.max(np.abs(raw_margin - reconstructed)))

        mean_abs = np.mean(np.abs(sv), axis=0)
        mean_signed = np.mean(sv, axis=0)
        total_abs = float(np.sum(mean_abs)) or 1.0

        ranked = sorted(
            [
                {
                    "feature": col,
                    "label": FEATURE_LABELS.get(col, col),
                    "mean_abs_shap": round(float(ma), 5),
                    "mean_shap": round(float(ms), 5),
                    "importance_share": round(float(ma / total_abs), 4),
                }
                for col, ma, ms in zip(feat_cols, mean_abs, mean_signed)
            ],
            key=lambda d: d["mean_abs_shap"],
            reverse=True,
        )
        global_by_horizon[h_str] = ranked
        additivity_checks[h_str] = {
            "n_samples_evaluated": int(len(X_sample)),
            "base_value_log_odds": round(base_val, 6),
            "max_additivity_error": round(max_abs_err, 8),
            "passed": bool(max_abs_err < 1e-4),
        }

    shap_json_name = f"shap_summary_{version}.json"
    shap_chart_name = f"shap_global_importance_{version}.png"
    cal_chart_name = f"shortage_calibration_{version}.png"

    summary_payload: dict[str, Any] = {
        "task": "shap_explainability_and_calibration",
        "model_version": version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_synthetic": True,
        "explainer_type": "shap.TreeExplainer",
        "additivity_verification": additivity_checks,
        "global_importance_by_horizon": global_by_horizon,
        "calibration_summary": {
            str(h): {
                "logistic_regression": {
                    "brier_score": metrics_data["horizons"][str(h)]["logistic_regression"]["test_tuned_threshold"]["brier_score"],
                    "ece": metrics_data["horizons"][str(h)]["logistic_regression"]["test_tuned_threshold"]["ece"],
                },
                "lightgbm_classifier": {
                    "brier_score": metrics_data["horizons"][str(h)]["lightgbm_classifier"]["test_tuned_threshold"]["brier_score"],
                    "ece": metrics_data["horizons"][str(h)]["lightgbm_classifier"]["test_tuned_threshold"]["ece"],
                },
            }
            for h in SHORTAGE_HORIZONS
        },
        "artifacts": {
            "shap_summary_json": shap_json_name,
            "shap_chart": shap_chart_name,
            "calibration_chart": cal_chart_name,
        },
    }

    (out_dir / shap_json_name).write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    (out_dir / "latest_shap_summary.json").write_text(
        json.dumps(
            {
                "model_version": version,
                "shap_summary_json": shap_json_name,
                "shap_chart": shap_chart_name,
                "calibration_chart": cal_chart_name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _save_shap_bar_chart(global_by_horizon, out_dir / shap_chart_name)
    _save_calibration_chart(metrics_data, out_dir / cal_chart_name)

    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 SHAP & calibration analysis.")
    parser.add_argument("--sample-size", type=int, default=1500)
    args = parser.parse_args()

    res = run_shap_and_calibration_analysis(sample_size=args.sample_size)
    print(
        json.dumps(
            {
                "model_version": res["model_version"],
                "additivity_verification": res["additivity_verification"],
                "top_5_features_7d": res["global_importance_by_horizon"]["7"][:5],
                "top_5_features_30d": res["global_importance_by_horizon"]["30"][:5],
                "calibration_summary": res["calibration_summary"],
                "artifacts": res["artifacts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
