"""Leak-free time-series feature engineering for medicine demand forecasting.

Every lag, rolling statistic, growth rate, and trend feature for date ``t``
uses ONLY observations from dates strictly prior to ``t`` (``shift(1)`` or more).
"""

from __future__ import annotations

from datetime import date
from typing import Sequence

import numpy as np
import pandas as pd

LAG_DAYS: tuple[int, ...] = (1, 7, 14, 30)
ROLLING_WINDOWS: tuple[int, ...] = (7, 14, 30)
MAX_LOOKBACK_DAYS = 30

DEMAND_FEATURE_COLUMNS: list[str] = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_30",
    "rolling_std_7",
    "rolling_std_14",
    "rolling_std_30",
    "day_of_week",
    "month",
    "week_of_year",
    "demand_growth_rate",
    "recent_demand_trend",
    "medicine_code",
]


def fit_medicine_encoder(medicine_ids: Sequence[str]) -> dict[str, int]:
    """Create a deterministic mapping from medicine_id to integer category code."""
    unique_ids = sorted({str(mid) for mid in medicine_ids})
    return {mid: idx for idx, mid in enumerate(unique_ids)}


def build_demand_features(
    df: pd.DataFrame,
    *,
    medicine_to_code: dict[str, int] | None = None,
    drop_na_lags: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build strictly backward-looking demand features for all medicines.

    Parameters
    ----------
    df:
        Preprocessed DataFrame containing ``medicine_id``, ``record_date``,
        and ``requested_quantity`` sorted chronologically.
    medicine_to_code:
        Optional pre-fitted medicine encoder mapping (use training mapping for
        test/inference to avoid encoding drift).
    drop_na_lags:
        If True, drop initial warm-up rows where ``lag_30`` is unavailable.
    """
    required = {"medicine_id", "record_date", "requested_quantity"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for feature engineering: {sorted(missing)}")

    work = df.copy()
    work["medicine_id"] = work["medicine_id"].astype(str)
    work["record_date"] = pd.to_datetime(work["record_date"]).dt.normalize()
    work["requested_quantity"] = work["requested_quantity"].astype(float)
    work = work.sort_values(["medicine_id", "record_date"]).reset_index(drop=True)

    encoder = (
        dict(medicine_to_code)
        if medicine_to_code is not None
        else fit_medicine_encoder(work["medicine_id"].tolist())
    )

    grp = work.groupby("medicine_id")["requested_quantity"]
    shifted_1 = grp.shift(1)

    for lag in LAG_DAYS:
        work[f"lag_{lag}"] = grp.shift(lag)

    for window in ROLLING_WINDOWS:
        rolling_obj = shifted_1.groupby(work["medicine_id"]).rolling(
            window=window, min_periods=window
        )
        work[f"rolling_mean_{window}"] = rolling_obj.mean().reset_index(level=0, drop=True)
        work[f"rolling_std_{window}"] = (
            rolling_obj.std(ddof=1).fillna(0.0).reset_index(level=0, drop=True)
        )

    # Calendar features known in advance for any target date
    work["day_of_week"] = work["record_date"].dt.dayofweek.astype(int)
    work["month"] = work["record_date"].dt.month.astype(int)
    work["week_of_year"] = work["record_date"].dt.isocalendar().week.astype(int)

    # Past-only demand momentum & trend ratios (smoothed denominator handles zero demand cleanly)
    work["demand_growth_rate"] = (
        (work["rolling_mean_7"] - work["rolling_mean_30"]) / (work["rolling_mean_30"] + 1.0)
    )
    work["recent_demand_trend"] = (
        (work["rolling_mean_7"] - work["rolling_mean_14"]) / (work["rolling_mean_14"] + 1.0)
    )

    # Unknown medicine IDs map to -1 (handled cleanly by LightGBM)
    work["medicine_code"] = work["medicine_id"].map(encoder).fillna(-1).astype(int)

    if drop_na_lags:
        work = work.dropna(subset=DEMAND_FEATURE_COLUMNS).reset_index(drop=True)

    return work, encoder


def chronological_split(
    df: pd.DataFrame,
    *,
    test_fraction: float = 0.20,
    split_date: str | date | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split a time-series DataFrame chronologically by global calendar date.

    Guarantees ``train_df['record_date'].max() < test_df['record_date'].min()``.
    """
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if not (0.0 < test_fraction < 1.0):
        raise ValueError("test_fraction must be strictly between 0 and 1.")

    work = df.copy()
    work["record_date"] = pd.to_datetime(work["record_date"]).dt.normalize()
    unique_dates = pd.Series(sorted(work["record_date"].unique()))

    if len(unique_dates) < 2:
        raise ValueError("Need at least 2 unique dates for a chronological split.")

    if split_date is None:
        cut_idx = int(np.floor(len(unique_dates) * (1.0 - test_fraction)))
        cut_idx = max(1, min(len(unique_dates) - 1, cut_idx))
        test_start = pd.Timestamp(unique_dates.iloc[cut_idx])
    else:
        test_start = pd.Timestamp(split_date).normalize()

    train_df = work[work["record_date"] < test_start].sort_values(
        ["medicine_id", "record_date"]
    ).reset_index(drop=True)
    test_df = work[work["record_date"] >= test_start].sort_values(
        ["medicine_id", "record_date"]
    ).reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Chronological split at {test_start.date()} produced empty train or test set."
        )

    assert train_df["record_date"].max() < test_df["record_date"].min()
    return train_df, test_df, test_start


def compute_single_step_features(
    history_values: Sequence[float] | np.ndarray,
    target_date: pd.Timestamp | date,
    medicine_code: int,
) -> dict[str, float]:
    """Compute exact 1-step-ahead features from the trailing observed/predicted history.

    Requires at least ``MAX_LOOKBACK_DAYS`` (30) values ending at ``target_date - 1 day``.
    """
    arr = np.asarray(history_values, dtype=float)
    if len(arr) < MAX_LOOKBACK_DAYS:
        # Left-pad short histories conservatively using the earliest observed value
        pad_val = float(arr[0]) if len(arr) > 0 else 0.0
        pad = np.full(MAX_LOOKBACK_DAYS - len(arr), pad_val, dtype=float)
        arr = np.concatenate([pad, arr])

    ts = pd.Timestamp(target_date)
    w7 = arr[-7:]
    w14 = arr[-14:]
    w30 = arr[-30:]

    rm7 = float(np.mean(w7))
    rm14 = float(np.mean(w14))
    rm30 = float(np.mean(w30))

    return {
        "lag_1": float(arr[-1]),
        "lag_7": float(arr[-7]),
        "lag_14": float(arr[-14]),
        "lag_30": float(arr[-30]),
        "rolling_mean_7": rm7,
        "rolling_mean_14": rm14,
        "rolling_mean_30": rm30,
        "rolling_std_7": float(np.std(w7, ddof=1)),
        "rolling_std_14": float(np.std(w14, ddof=1)),
        "rolling_std_30": float(np.std(w30, ddof=1)),
        "day_of_week": float(ts.dayofweek),
        "month": float(ts.month),
        "week_of_year": float(ts.isocalendar().week),
        "demand_growth_rate": (rm7 - rm30) / (rm30 + 1.0),
        "recent_demand_trend": (rm7 - rm14) / (rm14 + 1.0),
        "medicine_code": float(medicine_code),
    }
