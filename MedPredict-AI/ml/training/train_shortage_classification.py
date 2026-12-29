"""Training, purged chronological evaluation, and artifact persistence for Phase 5 shortage classifiers.

Usage (from MedPredict-AI/):
    python -m ml.training.train_shortage_classification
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.app.core.config import get_settings
from backend.app.database.session import get_session_factory
from ml.evaluation.classification_metrics import (
    evaluate_binary_predictions,
    rule_based_baseline_scores,
    select_validation_threshold,
)
from ml.features.shortage_features import (
    SHORTAGE_HORIZONS,
    build_expanding_window_forecasts,
    build_shortage_feature_table,
    feature_columns_for_horizon,
    purged_chronological_split,
)
from ml.preprocessing.shortage_data import load_shortage_dataset_from_db

MODEL_VERSION = "v1.0.0"
TRAIN_START_DATE = "2024-06-29"
VAL_START_DATE = "2025-05-01"
TEST_START_DATE = "2025-08-07"
RANDOM_STATE = 42


def _save_comparison_chart(report: dict[str, Any], output_path: Path) -> None:
    horizons = [str(h) for h in SHORTAGE_HORIZONS]
    labels = [f"{h}-Day" for h in horizons]

    rb_prauc = [report["horizons"][h]["rule_based_baseline"]["pr_auc"] or 0.0 for h in horizons]
    lr_prauc = [report["horizons"][h]["logistic_regression"]["test_tuned_threshold"]["pr_auc"] or 0.0 for h in horizons]
    lgb_prauc = [report["horizons"][h]["lightgbm_classifier"]["test_tuned_threshold"]["pr_auc"] or 0.0 for h in horizons]

    rb_rec = [report["horizons"][h]["rule_based_baseline"]["recall"] for h in horizons]
    lr_rec = [report["horizons"][h]["logistic_regression"]["test_tuned_threshold"]["recall"] for h in horizons]
    lgb_rec = [report["horizons"][h]["lightgbm_classifier"]["test_tuned_threshold"]["recall"] for h in horizons]

    x = np.arange(len(labels))
    w = 0.24

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.grid(axis="y", linestyle="--", alpha=0.25, color="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, color="#f8fafc")
        ax.tick_params(axis="y", colors="#cbd5e1")
        ax.set_ylim(0, 1.05)

    axes[0].bar(x - w, rb_prauc, w, label="Rule-Based Baseline", color="#f59e0b")
    axes[0].bar(x, lr_prauc, w, label="Logistic Regression", color="#38bdf8")
    axes[0].bar(x + w, lgb_prauc, w, label="LightGBM Classifier", color="#14b8a6")
    axes[0].set_title("Test PR-AUC by Horizon", color="#f8fafc", fontsize=12)
    axes[0].set_ylabel("PR-AUC (Higher is Better)", color="#cbd5e1")
    axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)

    axes[1].bar(x - w, rb_rec, w, label="Rule-Based Baseline", color="#f59e0b")
    axes[1].bar(x, lr_rec, w, label="Logistic Regression", color="#38bdf8")
    axes[1].bar(x + w, lgb_rec, w, label="LightGBM Classifier", color="#14b8a6")
    axes[1].set_title("Test Recall by Horizon (Val-Tuned Threshold)", color="#f8fafc", fontsize=12)
    axes[1].set_ylabel("Recall (Higher is Better)", color="#cbd5e1")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def _train_best_logreg(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[Pipeline, dict[str, Any]]:
    candidates: list[tuple[str | None, Pipeline, dict[str, Any]]] = []
    for cw in (None, "balanced"):
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.5,
                        class_weight=cw,
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        pipe.fit(X_tr, y_tr)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        val_metrics = evaluate_binary_predictions(y_val, val_prob, threshold=0.50)
        candidates.append((cw, pipe, val_metrics))

    # Select class weight option strictly by validation PR-AUC
    best_cw, best_pipe, best_val = max(
        candidates, key=lambda item: item[2]["pr_auc"] if item[2]["pr_auc"] is not None else -1.0
    )
    return best_pipe, {
        "selected_class_weight": best_cw,
        "validation_pr_auc_unweighted": candidates[0][2]["pr_auc"],
        "validation_pr_auc_balanced": candidates[1][2]["pr_auc"],
        "validation_metrics_at_050": best_val,
    }


def _train_best_lgbm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[lgb.LGBMClassifier, dict[str, Any]]:
    n_pos = int(y_tr.sum())
    n_neg = int(len(y_tr) - n_pos)
    balanced_spw = round(n_neg / max(1, n_pos), 3)

    candidates: list[tuple[float, lgb.LGBMClassifier, dict[str, Any], int]] = []
    for spw in (1.0, balanced_spw):
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=1000,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=2.0,
            scale_pos_weight=spw,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        best_iter = int(model.best_iteration_ or 100)
        val_prob = model.predict_proba(X_val)[:, 1]
        val_metrics = evaluate_binary_predictions(y_val, val_prob, threshold=0.50)
        candidates.append((spw, model, val_metrics, best_iter))

    best_spw, best_model, best_val, best_iter = max(
        candidates, key=lambda item: item[2]["pr_auc"] if item[2]["pr_auc"] is not None else -1.0
    )
    return best_model, {
        "selected_scale_pos_weight": best_spw,
        "balanced_ratio_in_train": balanced_spw,
        "best_iteration_early_stop": best_iter,
        "validation_pr_auc_unweighted": candidates[0][2]["pr_auc"],
        "validation_pr_auc_weighted": candidates[1][2]["pr_auc"],
        "validation_metrics_at_050": best_val,
    }


def train_and_evaluate(
    *,
    artifacts_dir: Path | None = None,
    version: str = MODEL_VERSION,
) -> dict[str, Any]:
    """Run complete Phase 5 training, evaluation, and artifact persistence pipeline."""
    settings = get_settings()
    out_dir = Path(artifacts_dir) if artifacts_dir is not None else settings.resolved_ml_artifacts_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    safety_buffer = float(settings.safety_buffer_days)

    # Step A: Extract all 6 tables read-only from PostgreSQL
    session_factory = get_session_factory()
    with session_factory() as session:
        data = load_shortage_dataset_from_db(session)

    if data["inventory_history"].empty or data["demand_history"].empty:
        raise RuntimeError("PostgreSQL tables are empty. Run Phase 3 seeding first.")

    # Step B & C: Expanding-window leakage-safe Phase 4 forecasts + feature table + targets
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

    horizon_reports: dict[str, Any] = {}
    saved_model_files: dict[str, str] = {}

    for h in SHORTAGE_HORIZONS:
        feat_cols = feature_columns_for_horizon(h)
        target_col = f"stockout_{h}d"

        train_df, val_df, test_df = purged_chronological_split(
            feature_table,
            horizon_days=h,
            train_start_date=TRAIN_START_DATE,
            val_start_date=VAL_START_DATE,
            test_start_date=TEST_START_DATE,
        )

        X_tr, y_tr = train_df[feat_cols], train_df[target_col].to_numpy(dtype=int)
        X_val, y_val = val_df[feat_cols], val_df[target_col].to_numpy(dtype=int)
        X_te, y_te = test_df[feat_cols], test_df[target_col].to_numpy(dtype=int)

        # Step D: Logistic Regression
        logreg_model, logreg_meta = _train_best_logreg(X_tr, y_tr, X_val, y_val)
        val_prob_lr = logreg_model.predict_proba(X_val)[:, 1]
        thr_lr = select_validation_threshold(y_val, val_prob_lr, beta=1.5, max_fpr=0.40)
        te_prob_lr = logreg_model.predict_proba(X_te)[:, 1]
        lr_eval_050 = evaluate_binary_predictions(y_te, te_prob_lr, threshold=0.50)
        lr_eval_tuned = evaluate_binary_predictions(y_te, te_prob_lr, threshold=thr_lr)

        # Step E: LightGBM Classifier
        lgbm_model, lgbm_meta = _train_best_lgbm(X_tr, y_tr, X_val, y_val)
        val_prob_lgb = lgbm_model.predict_proba(X_val)[:, 1]
        thr_lgb = select_validation_threshold(y_val, val_prob_lgb, beta=1.5, max_fpr=0.40)
        te_prob_lgb = lgbm_model.predict_proba(X_te)[:, 1]
        lgb_eval_050 = evaluate_binary_predictions(y_te, te_prob_lgb, threshold=0.50)
        lgb_eval_tuned = evaluate_binary_predictions(y_te, te_prob_lgb, threshold=thr_lgb)

        # Step F: Transparent Rule-Based Baseline
        rb_alert, rb_score = rule_based_baseline_scores(
            test_df["stock_coverage_days"].to_numpy(dtype=float),
            test_df["expected_lead_time_days"].to_numpy(dtype=float),
            safety_buffer_days=safety_buffer,
        )
        rb_eval = evaluate_binary_predictions(y_te, rb_score, threshold=0.50)
        rb_eval["rule_definition"] = (
            f"stock_coverage_days < expected_lead_time_days + {safety_buffer:.1f}"
        )

        # Honest gain feature importance from LightGBM
        gain_imp = lgbm_model.booster_.feature_importance(importance_type="gain")
        tot_gain = float(np.sum(gain_imp)) or 1.0
        top_features = sorted(
            [
                {"feature": c, "gain": round(float(g), 2), "share": round(float(g / tot_gain), 4)}
                for c, g in zip(feat_cols, gain_imp)
            ],
            key=lambda x: x["gain"],
            reverse=True,
        )[:12]

        # Honest model comparison
        model_scores = {
            "lightgbm_classifier": lgb_eval_tuned["pr_auc"] or 0.0,
            "logistic_regression": lr_eval_tuned["pr_auc"] or 0.0,
            "rule_based_baseline": rb_eval["pr_auc"] or 0.0,
        }
        best_model = max(model_scores, key=lambda k: model_scores[k])

        artifact_name = f"shortage_models_h{h}_{version}.joblib"
        joblib.dump(
            {
                "horizon_days": h,
                "model_version": version,
                "feature_columns": feat_cols,
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                "is_synthetic": True,
                "logistic_regression": {
                    "model_name": "logistic_regression_shortage",
                    "pipeline": logreg_model,
                    "decision_threshold": thr_lr,
                    "class_weight": logreg_meta["selected_class_weight"],
                },
                "lightgbm_classifier": {
                    "model_name": "lightgbm_shortage_classifier",
                    "model": lgbm_model,
                    "decision_threshold": thr_lgb,
                    "scale_pos_weight": lgbm_meta["selected_scale_pos_weight"],
                },
                "rule_based_safety_buffer_days": safety_buffer,
            },
            out_dir / artifact_name,
        )
        saved_model_files[str(h)] = artifact_name

        horizon_reports[str(h)] = {
            "horizon_days": h,
            "feature_columns": feat_cols,
            "split": {
                "train_start_date": train_df["record_date"].min().date().isoformat(),
                "train_end_date": train_df["record_date"].max().date().isoformat(),
                "train_rows": int(len(train_df)),
                "train_positive_rate": round(float(y_tr.mean()), 4),
                "val_start_date": val_df["record_date"].min().date().isoformat(),
                "val_end_date": val_df["record_date"].max().date().isoformat(),
                "val_rows": int(len(val_df)),
                "val_positive_rate": round(float(y_val.mean()), 4),
                "test_start_date": test_df["record_date"].min().date().isoformat(),
                "test_end_date": test_df["record_date"].max().date().isoformat(),
                "test_rows": int(len(test_df)),
                "test_positive_rate": round(float(y_te.mean()), 4),
                "purge_gap_days": h,
            },
            "rule_based_baseline": rb_eval,
            "logistic_regression": {
                **logreg_meta,
                "selected_threshold": thr_lr,
                "test_default_050": lr_eval_050,
                "test_tuned_threshold": lr_eval_tuned,
            },
            "lightgbm_classifier": {
                **lgbm_meta,
                "selected_threshold": thr_lgb,
                "test_default_050": lgb_eval_050,
                "test_tuned_threshold": lgb_eval_tuned,
                "top_features_gain": top_features,
            },
            "comparison": {
                "pr_auc_by_model": model_scores,
                "best_model_by_pr_auc": best_model,
                "lgbm_beats_logreg_pr_auc": bool(
                    model_scores["lightgbm_classifier"] > model_scores["logistic_regression"]
                ),
                "lgbm_beats_baseline_pr_auc": bool(
                    model_scores["lightgbm_classifier"] > model_scores["rule_based_baseline"]
                ),
                "logreg_beats_baseline_pr_auc": bool(
                    model_scores["logistic_regression"] > model_scores["rule_based_baseline"]
                ),
            },
            "artifact_file": artifact_name,
        }

    metrics_name = f"shortage_prediction_metrics_{version}.json"
    chart_name = f"shortage_comparison_{version}.png"
    full_report: dict[str, Any] = {
        "task": "early_shortage_classification",
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_synthetic": True,
        "disclaimer": (
            "Trained and evaluated exclusively on 100% synthetic pharmacy simulation data. "
            "Probabilities should not be interpreted as clinically validated real-world risks."
        ),
        "label_definition": (
            "stockout_Hd = 1 iff any actual stockout/unmet-demand event occurs strictly in "
            "[t+1, t+H]. Incomplete future windows are excluded."
        ),
        "demand_forecast_feature_strategy": (
            "Expanding-window LightGBM demand forecasts (warmup=180d, block=60d) trained "
            "strictly on demand prior to each block cutoff date."
        ),
        "split_strategy": "purged_chronological_by_calendar_date",
        "horizons": horizon_reports,
        "artifacts": {
            "models_by_horizon": saved_model_files,
            "metrics_json": metrics_name,
            "comparison_chart": chart_name,
        },
    }

    (out_dir / metrics_name).write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    (out_dir / "latest_shortage_model.json").write_text(
        json.dumps(
            {
                "model_version": version,
                "models_by_horizon": saved_model_files,
                "metrics_json": metrics_name,
                "comparison_chart": chart_name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _save_comparison_chart(full_report, out_dir / chart_name)
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate MedPredict AI shortage classifiers.")
    parser.add_argument("--version", type=str, default=MODEL_VERSION)
    args = parser.parse_args()

    report = train_and_evaluate(version=args.version)
    compact: dict[str, Any] = {"model_version": report["model_version"], "horizons": {}}
    for h, hr in report["horizons"].items():
        compact["horizons"][h] = {
            "split": hr["split"],
            "rule_based_baseline": {
                k: hr["rule_based_baseline"][k]
                for k in ("precision", "recall", "f1", "pr_auc", "roc_auc", "false_positive_rate", "brier_score")
            },
            "logistic_regression_tuned": {
                k: hr["logistic_regression"]["test_tuned_threshold"][k]
                for k in ("threshold", "precision", "recall", "f1", "pr_auc", "roc_auc", "false_positive_rate", "brier_score", "ece")
            },
            "logistic_regression_class_weight": hr["logistic_regression"]["selected_class_weight"],
            "lightgbm_tuned": {
                k: hr["lightgbm_classifier"]["test_tuned_threshold"][k]
                for k in ("threshold", "precision", "recall", "f1", "pr_auc", "roc_auc", "false_positive_rate", "brier_score", "ece")
            },
            "lightgbm_scale_pos_weight": hr["lightgbm_classifier"]["selected_scale_pos_weight"],
            "comparison": hr["comparison"],
        }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
