"""Phase 4 unit and integration tests for medicine demand forecasting."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.database.session import check_database_health, get_session_factory
from backend.app.ml.demand_service import (
    forecast_all_medicines,
    forecast_medicine,
    get_demand_model_metadata,
    load_demand_artifacts,
)
from ml.evaluation.demand_metrics import compute_mae, compute_rmse, compute_wape
from ml.features.demand_features import (
    DEMAND_FEATURE_COLUMNS,
    build_demand_features,
    chronological_split,
)
from ml.preprocessing.demand_preprocessing import preprocess_demand_series
from ml.training.demand_models import MovingAverageBaseline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"


def _make_series(medicine_id: str, values: list[float], start: date = date(2025, 1, 1)) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "medicine_id": [medicine_id] * len(values),
            "record_date": [start + timedelta(days=i) for i in range(len(values))],
            "requested_quantity": values,
        }
    )


def test_preprocessing_handles_missing_dates_and_preserves_zeros() -> None:
    df = pd.DataFrame(
        {
            "medicine_id": ["MED-A", "MED-A", "MED-A"],
            "record_date": [date(2025, 1, 3), date(2025, 1, 1), date(2025, 1, 5)],
            "requested_quantity": [0.0, 10.0, 4.0],
        }
    )
    clean, summary = preprocess_demand_series(df, fill_missing_dates=True)
    assert len(clean) == 5
    assert list(clean["record_date"].dt.date) == [date(2025, 1, i) for i in range(1, 6)]
    assert list(clean["requested_quantity"]) == [10.0, 0.0, 0.0, 0.0, 4.0]
    assert list(clean["is_missing_filled"]) == [False, True, False, True, False]
    assert summary["missing_dates_filled"] == 2
    assert summary["zero_demand_days"] == 3


def test_preprocessing_rejects_negative_and_duplicate_rows() -> None:
    neg = _make_series("MED-A", [5.0, -1.0, 3.0])
    with pytest.raises(ValueError, match="negative"):
        preprocess_demand_series(neg)

    dup = pd.DataFrame(
        {
            "medicine_id": ["MED-A", "MED-A"],
            "record_date": [date(2025, 1, 1), date(2025, 1, 1)],
            "requested_quantity": [5.0, 6.0],
        }
    )
    with pytest.raises(ValueError, match="Duplicate"):
        preprocess_demand_series(dup)


def test_lag_and_rolling_features_exact_and_exclude_current_day() -> None:
    values = [float(i) for i in range(1, 41)]  # 1..40
    df = _make_series("MED-A", values)
    feat_df, _ = build_demand_features(df, drop_na_lags=True)

    # First valid row is index 30 (value=31.0, strictly preceded by 1..30)
    row = feat_df.iloc[0]
    assert row["requested_quantity"] == 31.0
    assert row["lag_1"] == 30.0
    assert row["lag_7"] == 24.0
    assert row["lag_14"] == 17.0
    assert row["lag_30"] == 1.0
    assert row["rolling_mean_7"] == pytest.approx(np.mean(range(24, 31)))
    assert row["rolling_mean_14"] == pytest.approx(np.mean(range(17, 31)))
    assert row["rolling_mean_30"] == pytest.approx(np.mean(range(1, 31)))
    assert row["rolling_std_7"] == pytest.approx(np.std(range(24, 31), ddof=1))
    assert row["demand_growth_rate"] == pytest.approx(
        (row["rolling_mean_7"] - row["rolling_mean_30"]) / (row["rolling_mean_30"] + 1.0)
    )
    assert row["recent_demand_trend"] == pytest.approx(
        (row["rolling_mean_7"] - row["rolling_mean_14"]) / (row["rolling_mean_14"] + 1.0)
    )
    assert set(DEMAND_FEATURE_COLUMNS).issubset(feat_df.columns)


def test_no_future_data_leakage_in_features() -> None:
    rng = np.random.default_rng(7)
    base_vals = rng.integers(5, 50, size=60).astype(float).tolist()
    df_orig = _make_series("MED-A", base_vals)
    cutoff_date = pd.Timestamp(date(2025, 1, 1) + timedelta(days=45))

    # Corrupt ALL target observations strictly AFTER cutoff_date
    df_mut = df_orig.copy()
    mask_future = pd.to_datetime(df_mut["record_date"]) > cutoff_date
    df_mut.loc[mask_future, "requested_quantity"] = 99999.0

    feat_orig, enc = build_demand_features(df_orig, drop_na_lags=True)
    feat_mut, _ = build_demand_features(df_mut, medicine_to_code=enc, drop_na_lags=True)

    # Features for all dates <= cutoff_date + 1 day must be IDENTICAL (shift >= 1)
    check_date = cutoff_date + pd.Timedelta(days=1)
    sub_orig = feat_orig[feat_orig["record_date"] <= check_date][DEMAND_FEATURE_COLUMNS].reset_index(drop=True)
    sub_mut = feat_mut[feat_mut["record_date"] <= check_date][DEMAND_FEATURE_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(sub_orig, sub_mut)


def test_chronological_split_never_shuffles_or_overlaps() -> None:
    df_a = _make_series("MED-A", [float(i) for i in range(100)])
    df_b = _make_series("MED-B", [float(i * 2) for i in range(100)])
    df = pd.concat([df_a, df_b], ignore_index=True)

    train_df, test_df, split_dt = chronological_split(df, test_fraction=0.20)
    assert train_df["record_date"].max() < split_dt
    assert test_df["record_date"].min() == split_dt
    assert len(train_df) == 160
    assert len(test_df) == 40
    # Verify monotonic dates inside each medicine
    for _, grp in test_df.groupby("medicine_id"):
        assert grp["record_date"].is_monotonic_increasing


def test_zero_demand_medicine_features_and_baseline_forecast() -> None:
    df = _make_series("MED-ZERO", [0.0] * 45)
    feat_df, _ = build_demand_features(df, drop_na_lags=True)
    assert not feat_df[DEMAND_FEATURE_COLUMNS].isna().any().any()
    assert (feat_df["rolling_mean_7"] == 0.0).all()
    assert (feat_df["rolling_std_7"] == 0.0).all()

    bl = MovingAverageBaseline(window=14)
    preds = bl.predict_horizon([0.0] * 45, date(2025, 2, 14), horizon_days=14)
    assert len(preds) == 14
    assert all(p["predicted_demand"] == 0.0 for p in preds)
    assert compute_wape(np.zeros(14), np.zeros(14)) == 0.0


def test_demand_metrics_exact_values() -> None:
    yt = np.array([10.0, 20.0, 30.0])
    yp = np.array([12.0, 18.0, 33.0])
    assert compute_mae(yt, yp) == pytest.approx((2 + 2 + 3) / 3)
    assert compute_rmse(yt, yp) == pytest.approx(np.sqrt((4 + 4 + 9) / 3))
    assert compute_wape(yt, yp) == pytest.approx(7 / 60)


def test_trained_artifacts_and_prediction_service_outputs() -> None:
    if not (ARTIFACTS_DIR / "latest_demand_model.json").exists():
        pytest.skip("Demand forecasting artifacts not yet trained.")

    bundle = load_demand_artifacts()
    forecaster = bundle["forecaster"]
    assert forecaster.version == bundle["model_version"]

    meta = get_demand_model_metadata()
    assert meta["is_synthetic"] is True
    assert set(meta["horizons"].keys()) == {"7", "14", "30"}

    # Zero-demand forecast through trained LightGBM must remain non-negative and finite
    zero_preds = forecaster.predict_horizon([0.0] * 40, date(2025, 12, 30), 7, "MED-ZERO")
    assert len(zero_preds) == 7
    assert all(np.isfinite(p["predicted_demand"]) and p["predicted_demand"] >= 0.0 for p in zero_preds)

    # Check live DB prediction service if PostgreSQL is connected
    if not check_database_health()["connected"]:
        pytest.skip("Live PostgreSQL not connected for forecast service test.")

    session_factory = get_session_factory()
    with session_factory() as session:
        for h in (7, 14, 30):
            res = forecast_medicine(session, "MED-001", horizon_days=h, model_type="lgbm")
            assert res["horizon_days"] == h
            assert len(res["daily_forecasts"]) == h
            assert all(p["predicted_demand"] >= 0.0 for p in res["daily_forecasts"])
            assert res["daily_forecasts"][0]["date"] > res["last_observed_date"]
            assert res["daily_forecasts"][0]["day_ahead"] == 1
            assert res["daily_forecasts"][-1]["day_ahead"] == h
            assert "baseline_comparison" in res

        # Batch forecast for all 50 medicines
        all_res = forecast_all_medicines(session, horizon_days=7, model_type="lgbm")
        assert len(all_res) == 50
        assert all(len(r["daily_forecasts"]) == 7 for r in all_res)

        # Invalid horizon / unknown medicine raise ValueError
        with pytest.raises(ValueError, match="Unsupported horizon_days"):
            forecast_medicine(session, "MED-001", horizon_days=10)
        with pytest.raises(ValueError, match="No demand history found"):
            forecast_medicine(session, "MED-DOES-NOT-EXIST", horizon_days=7)
