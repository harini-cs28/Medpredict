"""Classification, calibration, threshold-tuning, and rule-based baseline metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bins."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(yt)
    ece = 0.0
    bin_stats: list[dict[str, Any]] = []

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        mean_pred = float(np.mean(yp[mask]))
        mean_actual = float(np.mean(yt[mask]))
        gap = abs(mean_actual - mean_pred)
        ece += (count / total) * gap
        bin_stats.append(
            {
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": count,
                "mean_predicted_prob": round(mean_pred, 4),
                "observed_positive_rate": round(mean_actual, 4),
            }
        )
    return float(ece), bin_stats


def select_validation_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    beta: float = 1.5,
    max_fpr: float = 0.40,
) -> float:
    """Select probability threshold strictly on validation set.

    Maximizes F-beta (``beta=1.5`` slightly prioritizes recall over precision
    for early shortage warning) subject to ``FPR <= max_fpr`` when feasible.
    Falls back to unconstrained best F-beta if no candidate meets ``max_fpr``.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    candidates = np.linspace(0.10, 0.90, 81)

    best_t = 0.50
    best_score = -1.0
    fallback_t = 0.50
    fallback_score = -1.0

    for t in candidates:
        pred = (yp >= t).astype(int)
        score = float(fbeta_score(yt, pred, beta=beta, zero_division=0))
        if score > fallback_score:
            fallback_score = score
            fallback_t = float(t)

        tn, fp, _, _ = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        fpr = fp / max(1, fp + tn)
        if fpr <= max_fpr and score > best_score:
            best_score = score
            best_t = float(t)

    return round(best_t if best_score >= 0.0 else fallback_t, 2)


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute comprehensive binary classification & probability calibration metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (yp >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(yt, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    has_both_classes = len(np.unique(yt)) == 2
    pr_auc = float(average_precision_score(yt, yp)) if has_both_classes else None
    roc_auc = float(roc_auc_score(yt, yp)) if has_both_classes else None
    brier = float(brier_score_loss(yt, yp))
    ece, bins = compute_ece(yt, yp, n_bins=10)

    return {
        "n_samples": int(len(yt)),
        "positive_count": int(yt.sum()),
        "positive_rate": round(float(yt.mean()), 4),
        "threshold": round(float(threshold), 2),
        "precision": round(float(precision_score(yt, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, y_pred, zero_division=0)), 4),
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "false_positive_rate": round(fpr, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "calibration_bins": bins,
    }


def rule_based_baseline_scores(
    stock_coverage_days: np.ndarray,
    expected_lead_time_days: np.ndarray,
    safety_buffer_days: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Transparent coverage-gap baseline rule.

    Alert = 1 iff ``stock_coverage_days < expected_lead_time_days + safety_buffer_days``.
    Also returns a normalized risk score in [0, 1] for threshold-free curve metrics.
    """
    cov = np.asarray(stock_coverage_days, dtype=float)
    lt = np.asarray(expected_lead_time_days, dtype=float)
    needed = np.maximum(lt + safety_buffer_days, 1.0)
    gap = needed - cov
    binary_alert = (gap > 0.0).astype(int)
    # Smooth monotone score mapping gap<=0 -> <0.5, gap>0 -> >0.5
    risk_score = np.clip(0.5 + 0.5 * (gap / needed), 0.0, 1.0)
    return binary_alert, risk_score


def classify_risk_level(
    probability: float,
    *,
    medium_threshold: float = 0.30,
    high_threshold: float = 0.60,
    critical_threshold: float = 0.80,
) -> str:
    """Map predicted probability into configurable Low/Medium/High/Critical tiers."""
    p = float(probability)
    if p >= critical_threshold:
        return "Critical"
    if p >= high_threshold:
        return "High"
    if p >= medium_threshold:
        return "Medium"
    return "Low"
