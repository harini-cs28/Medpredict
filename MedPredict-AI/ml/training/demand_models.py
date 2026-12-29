"""Forecasting model implementations: Moving Average baseline and LightGBM Regressor."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.features.demand_features import (
    DEMAND_FEATURE_COLUMNS,
    MAX_LOOKBACK_DAYS,
    compute_single_step_features,
)


def _pad_history(values: Sequence[float] | np.ndarray, min_len: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return np.zeros(min_len, dtype=float)
    if len(arr) < min_len:
        pad = np.full(min_len - len(arr), float(arr[0]), dtype=float)
        return np.concatenate([pad, arr])
    return arr


class MovingAverageBaseline:
    """Transparent trailing moving-average demand baseline.

    Predicts the mean of the last ``window`` observed daily demands held flat
    over the requested forecast horizon, clipped to non-negative values.
    """

    def __init__(self, window: int = 14) -> None:
        if window < 1:
            raise ValueError("MovingAverageBaseline window must be >= 1.")
        self.window = int(window)
        self.name = f"moving_average_{self.window}d"

    def predict_horizon(
        self,
        history_values: Sequence[float] | np.ndarray,
        last_observed_date: date | pd.Timestamp,
        horizon_days: int,
    ) -> list[dict[str, Any]]:
        if horizon_days < 1:
            raise ValueError("horizon_days must be >= 1.")
        arr = np.asarray(history_values, dtype=float)
        if len(arr) == 0:
            mean_val = 0.0
        else:
            tail = arr[-self.window :]
            mean_val = float(max(0.0, np.mean(tail)))

        base_date = pd.Timestamp(last_observed_date).date()
        return [
            {
                "date": (base_date + timedelta(days=step)).isoformat(),
                "day_ahead": step,
                "predicted_demand": round(mean_val, 3),
            }
            for step in range(1, horizon_days + 1)
        ]

    def predict_array(
        self, history_values: Sequence[float] | np.ndarray, horizon_days: int
    ) -> np.ndarray:
        arr = np.asarray(history_values, dtype=float)
        mean_val = 0.0 if len(arr) == 0 else float(max(0.0, np.mean(arr[-self.window :])))
        return np.full(horizon_days, mean_val, dtype=float)


class LightGBMDemandForecaster:
    """Global pooled LightGBM Regressor with leak-free recursive multi-step forecasting."""

    def __init__(
        self,
        model: lgb.LGBMRegressor,
        medicine_to_code: dict[str, int],
        feature_columns: list[str] | None = None,
        version: str = "v1.0.0",
    ) -> None:
        self.model = model
        self.medicine_to_code = dict(medicine_to_code)
        self.feature_columns = list(feature_columns or DEMAND_FEATURE_COLUMNS)
        self.version = version
        self.name = "lightgbm_demand_regressor"

    def predict_matrix(self, X: pd.DataFrame) -> np.ndarray:
        """Predict non-negative demand from a prepared feature DataFrame."""
        preds = self.model.predict(X[self.feature_columns])
        return np.clip(np.asarray(preds, dtype=float), 0.0, None)

    def predict_horizon(
        self,
        history_values: Sequence[float] | np.ndarray,
        last_observed_date: date | pd.Timestamp,
        horizon_days: int,
        medicine_id: str,
    ) -> list[dict[str, Any]]:
        """Generate recursive daily forecasts for steps ``t+1 .. t+horizon_days``."""
        if horizon_days < 1:
            raise ValueError("horizon_days must be >= 1.")

        buffer = list(_pad_history(history_values, MAX_LOOKBACK_DAYS)[-MAX_LOOKBACK_DAYS:])
        med_code = self.medicine_to_code.get(str(medicine_id), -1)
        base_date = pd.Timestamp(last_observed_date).date()
        forecasts: list[dict[str, Any]] = []

        for step in range(1, horizon_days + 1):
            target_dt = base_date + timedelta(days=step)
            feat_row = compute_single_step_features(buffer, target_dt, med_code)
            X_step = pd.DataFrame([feat_row], columns=self.feature_columns)
            pred = float(np.clip(self.model.predict(X_step)[0], 0.0, None))
            buffer.append(pred)
            buffer = buffer[-MAX_LOOKBACK_DAYS:]
            forecasts.append(
                {
                    "date": target_dt.isoformat(),
                    "day_ahead": step,
                    "predicted_demand": round(pred, 3),
                }
            )
        return forecasts

    def predict_batch_horizons(
        self,
        histories: list[np.ndarray],
        origin_dates: list[pd.Timestamp],
        medicine_ids: list[str],
        horizon_days: int,
    ) -> np.ndarray:
        """Vectorized recursive rollout returning shape ``(n_series, horizon_days)``.

        Mathematically identical to calling ``predict_horizon`` per series, while
        issuing only ``horizon_days`` LightGBM predict calls for fast backtesting.
        """
        n_series = len(histories)
        if n_series == 0:
            return np.empty((0, horizon_days), dtype=float)

        buf = np.vstack([_pad_history(h, MAX_LOOKBACK_DAYS)[-MAX_LOOKBACK_DAYS:] for h in histories])
        med_codes = np.array(
            [float(self.medicine_to_code.get(str(mid), -1)) for mid in medicine_ids],
            dtype=float,
        )
        preds = np.zeros((n_series, horizon_days), dtype=float)

        for step in range(horizon_days):
            target_dates = [pd.Timestamp(d) + pd.Timedelta(days=step + 1) for d in origin_dates]
            w7 = buf[:, -7:]
            w14 = buf[:, -14:]
            w30 = buf[:, -30:]

            rm7 = np.mean(w7, axis=1)
            rm14 = np.mean(w14, axis=1)
            rm30 = np.mean(w30, axis=1)

            feat_dict = {
                "lag_1": buf[:, -1],
                "lag_7": buf[:, -7],
                "lag_14": buf[:, -14],
                "lag_30": buf[:, -30],
                "rolling_mean_7": rm7,
                "rolling_mean_14": rm14,
                "rolling_mean_30": rm30,
                "rolling_std_7": np.std(w7, axis=1, ddof=1),
                "rolling_std_14": np.std(w14, axis=1, ddof=1),
                "rolling_std_30": np.std(w30, axis=1, ddof=1),
                "day_of_week": np.array([float(ts.dayofweek) for ts in target_dates], dtype=float),
                "month": np.array([float(ts.month) for ts in target_dates], dtype=float),
                "week_of_year": np.array([float(ts.isocalendar().week) for ts in target_dates], dtype=float),
                "demand_growth_rate": (rm7 - rm30) / (rm30 + 1.0),
                "recent_demand_trend": (rm7 - rm14) / (rm14 + 1.0),
                "medicine_code": med_codes,
            }
            X_step = pd.DataFrame(feat_dict, columns=self.feature_columns)
            step_pred = np.clip(np.asarray(self.model.predict(X_step), dtype=float), 0.0, None)
            preds[:, step] = step_pred
            buf = np.concatenate([buf[:, 1:], step_pred[:, None]], axis=1)

        return preds
