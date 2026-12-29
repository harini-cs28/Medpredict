"""Evaluation metrics for medicine demand forecasting."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0:
        raise ValueError("Cannot compute MAE on empty arrays.")
    return float(np.mean(np.abs(yt - yp)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0:
        raise ValueError("Cannot compute RMSE on empty arrays.")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (sum(|y - y_hat|) / sum(|y|)).

    Returns 0.0 when both actual and predicted sums are zero; returns NaN only
    if actual sum is zero while predictions are nonzero.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0:
        raise ValueError("Cannot compute WAPE on empty arrays.")
    denom = float(np.sum(np.abs(yt)))
    abs_err = float(np.sum(np.abs(yt - yp)))
    if denom == 0.0:
        return 0.0 if abs_err == 0.0 else float("nan")
    return float(abs_err / denom)


def evaluate_forecasts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute MAE, RMSE, WAPE, and summary totals for forecast evaluation."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    wape_val = compute_wape(yt, yp)
    return {
        "n_observations": int(len(yt)),
        "mae": round(compute_mae(yt, yp), 4),
        "rmse": round(compute_rmse(yt, yp), 4),
        "wape": round(wape_val, 4) if not np.isnan(wape_val) else None,
        "wape_pct": round(wape_val * 100.0, 2) if not np.isnan(wape_val) else None,
        "total_actual": round(float(np.sum(yt)), 2),
        "total_predicted": round(float(np.sum(yp)), 2),
        "bias": round(float(np.mean(yp - yt)), 4),
    }
