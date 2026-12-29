"""Leak-free target label generation and feature engineering for early shortage prediction.

All features at prediction cutoff date ``t`` (end of day ``t``) use strictly
information known on or before ``t``:
  - Demand history & inventory snapshot at date ``<= t``
  - Supplier delivery history ONLY for POs with ``actual_delivery_date <= t``
  - Incoming PO quantities ONLY for POs with ``order_date <= t`` and NOT yet
    delivered as of end of day ``t`` (using ``ordered_quantity``, never future
    ``received_quantity``)
  - Past stockout events at date ``<= t``
  - Expanding-window leakage-safe Phase 4 LightGBM demand forecasts trained
    strictly on demand prior to each block cutoff date.

Target labels ``stockout_7d``, ``stockout_14d``, ``stockout_30d`` use ONLY
future stockout events strictly inside ``[t + 1, t + H]``. Incomplete future
observation windows (``t + H > max_date``) are marked NaN and excluded.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.features.demand_features import (
    DEMAND_FEATURE_COLUMNS,
    build_demand_features,
    fit_medicine_encoder,
)
from ml.training.demand_models import LightGBMDemandForecaster

SHORTAGE_HORIZONS: tuple[int, ...] = (7, 14, 30)
DEFAULT_LEAD_TIME_DAYS = 7.0
COVERAGE_CAP_DAYS = 365.0
DAYS_SINCE_RECEIPT_CAP = 180.0

SHORTAGE_BASE_FEATURES: list[str] = [
    "available_stock",
    "stock_coverage_days",
    "avg_demand_7",
    "avg_demand_14",
    "avg_demand_30",
    "demand_growth_rate",
    "demand_volatility",
    "recent_demand_trend",
    "expected_lead_time_days",
    "supplier_missing",
    "supplier_delay_rate",
    "supplier_delivery_reliability",
    "supplier_avg_delay_days",
    "historical_shortage_freq_90d",
    "incoming_po_quantity",
    "has_overdue_open_po",
    "days_since_last_receipt",
    "stock_to_lead_time_ratio",
    "inventory_position_coverage_days",
    "is_critical",
    "day_of_week",
    "month",
]


def feature_columns_for_horizon(horizon_days: int) -> list[str]:
    """Return exact feature list for a given prediction horizon."""
    return [
        *SHORTAGE_BASE_FEATURES,
        f"forecast_demand_{horizon_days}d",
        f"forecast_coverage_ratio_{horizon_days}d",
    ]


def generate_shortage_targets(
    panel_df: pd.DataFrame,
    stockout_events: pd.DataFrame,
    demand_history: pd.DataFrame,
    horizons: tuple[int, ...] = SHORTAGE_HORIZONS,
) -> pd.DataFrame:
    """Create independent future binary targets ``stockout_7d/14d/30d``.

    For each medicine-date cutoff ``t`` and horizon ``H``, the target is:
      - ``1`` if any actual stockout/unmet-demand event occurs in ``[t+1, t+H]``
      - ``0`` if no such event occurs and the full window ``[t+1, t+H]`` is observed
      - ``NaN`` if ``t+H > max_date`` (incomplete future observation window)
    """
    base = panel_df[["medicine_id", "record_date"]].copy()
    base["medicine_id"] = base["medicine_id"].astype(str)
    base["record_date"] = pd.to_datetime(base["record_date"]).dt.normalize()
    base = base.sort_values(["medicine_id", "record_date"]).reset_index(drop=True)

    # Combine stockout_events and demand unmet_demand > 0 (should match 1-to-1)
    so_keys: set[tuple[str, pd.Timestamp]] = set()
    if not stockout_events.empty:
        so_dates = pd.to_datetime(stockout_events["event_date"]).dt.normalize()
        so_keys.update(zip(stockout_events["medicine_id"].astype(str), so_dates))
    if not demand_history.empty and "unmet_demand" in demand_history.columns:
        unmet_rows = demand_history[demand_history["unmet_demand"] > 0]
        if not unmet_rows.empty:
            unmet_dates = pd.to_datetime(unmet_rows["record_date"]).dt.normalize()
            so_keys.update(zip(unmet_rows["medicine_id"].astype(str), unmet_dates))

    base["is_stockout_day"] = [
        1 if (mid, dt) in so_keys else 0
        for mid, dt in zip(base["medicine_id"], base["record_date"])
    ]

    out_frames: list[pd.DataFrame] = []
    for _, grp in base.groupby("medicine_id", sort=True):
        grp = grp.sort_values("record_date").reset_index(drop=True)
        # Enforce contiguous daily spacing per medicine for exact calendar horizons
        n = len(grp)
        flags = grp["is_stockout_day"].to_numpy(dtype=int)
        dates_arr = grp["record_date"].to_numpy(dtype="datetime64[ns]")
        is_contiguous = (
            n <= 1
            or bool(np.all(np.diff(dates_arr) == np.timedelta64(1, "D")))
        )
        if not is_contiguous:
            raise ValueError(
                f"Non-contiguous daily dates found for {grp['medicine_id'].iloc[0]} during target generation."
            )

        for h in horizons:
            target = np.full(n, np.nan, dtype=float)
            if n > h:
                # Future prefix sum gives O(n) exact sum over [t+1 .. t+h]
                csum = np.concatenate([[0], np.cumsum(flags)])
                # For index i in 0 .. n-h-1: sum(flags[i+1 : i+1+h]) = csum[i+1+h] - csum[i+1]
                idx = np.arange(n - h)
                future_sum = csum[idx + 1 + h] - csum[idx + 1]
                target[: n - h] = (future_sum > 0).astype(float)
            grp[f"stockout_{h}d"] = target

        out_frames.append(grp)

    return pd.concat(out_frames, ignore_index=True)


def _compute_supplier_history_features(
    unique_dates: np.ndarray,
    purchase_orders: pd.DataFrame,
    supplier_ids: list[str],
) -> pd.DataFrame:
    """Compute strictly past-only supplier delivery reliability metrics for each (supplier_id, date).

    Only POs with ``actual_delivery_date <= t`` are visible on date ``t``.
    Future deliveries and pending PO outcomes are never inspected.
    """
    if purchase_orders.empty:
        rows = []
        for sid in supplier_ids:
            for d in unique_dates:
                rows.append(
                    {
                        "supplier_id": sid,
                        "record_date": pd.Timestamp(d),
                        "supplier_delay_rate": 0.0,
                        "supplier_delivery_reliability": 1.0,
                        "supplier_avg_delay_days": 0.0,
                    }
                )
        return pd.DataFrame(rows)

    po = purchase_orders.copy()
    po["supplier_id"] = po["supplier_id"].astype(str)
    po["actual_delivery_date"] = pd.to_datetime(po["actual_delivery_date"], errors="coerce").dt.normalize()
    delivered = po[
        po["status"].isin(["delivered", "partial"]) & po["actual_delivery_date"].notna()
    ].copy()
    delivered["is_delayed_f"] = delivered["is_delayed"].map({True: 1.0, False: 0.0}).fillna(0.0).astype(float)
    delivered["is_partial_f"] = delivered["is_partial"].map({True: 1.0, False: 0.0}).fillna(0.0).astype(float)
    delivered["delay_days_f"] = pd.to_numeric(delivered["delay_days"], errors="coerce").fillna(0.0).astype(float)

    rows: list[dict[str, Any]] = []
    dates_ts = [pd.Timestamp(d) for d in unique_dates]
    dates_np = np.asarray(unique_dates, dtype="datetime64[ns]")

    for sid in supplier_ids:
        sub = delivered[delivered["supplier_id"] == sid].sort_values("actual_delivery_date")
        if sub.empty:
            for d_ts in dates_ts:
                rows.append(
                    {
                        "supplier_id": sid,
                        "record_date": d_ts,
                        "supplier_delay_rate": 0.0,
                        "supplier_delivery_reliability": 1.0,
                        "supplier_avg_delay_days": 0.0,
                    }
                )
            continue

        del_dates = sub["actual_delivery_date"].to_numpy(dtype="datetime64[ns]")
        delayed_vals = sub["is_delayed_f"].to_numpy(dtype=float)
        partial_vals = sub["is_partial_f"].to_numpy(dtype=float)
        delay_days_vals = sub["delay_days_f"].to_numpy(dtype=float)

        # Prefix sums for O(1) lookup of all deliveries with actual_delivery_date <= t
        end_idx = np.searchsorted(del_dates, dates_np, side="right")
        start_90_dates = dates_np - np.timedelta64(90, "D")
        start_idx = np.searchsorted(del_dates, start_90_dates, side="right")

        c_del = np.concatenate([[0.0], np.cumsum(delayed_vals)])
        c_par = np.concatenate([[0.0], np.cumsum(partial_vals)])
        c_day = np.concatenate([[0.0], np.cumsum(delay_days_vals)])

        for i, d_ts in enumerate(dates_ts):
            e = int(end_idx[i])
            s = int(start_idx[i])
            cnt_90 = e - s
            if cnt_90 >= 3:
                d_rate = (c_del[e] - c_del[s]) / cnt_90
                p_rate = (c_par[e] - c_par[s]) / cnt_90
                avg_delay = (c_day[e] - c_day[s]) / cnt_90
            elif e > 0:
                d_rate = c_del[e] / e
                p_rate = c_par[e] / e
                avg_delay = c_day[e] / e
            else:
                d_rate = 0.0
                p_rate = 0.0
                avg_delay = 0.0

            reliability = float(max(0.0, min(1.0, 1.0 - (0.6 * d_rate + 0.4 * p_rate))))
            rows.append(
                {
                    "supplier_id": sid,
                    "record_date": d_ts,
                    "supplier_delay_rate": d_rate,
                    "supplier_delivery_reliability": reliability,
                    "supplier_avg_delay_days": avg_delay,
                }
            )

    return pd.DataFrame(rows)


def _compute_incoming_po_features(
    base_df: pd.DataFrame,
    purchase_orders: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute open incoming PO quantity and overdue flag known at end of day ``t``.

    A PO is known open at cutoff ``t`` iff:
      ``order_date <= t`` AND (``actual_delivery_date IS NULL`` OR ``actual_delivery_date > t``).
    Uses ``ordered_quantity`` (known on ``order_date``), NEVER future ``received_quantity``.
    """
    n = len(base_df)
    in_transit = np.zeros(n, dtype=float)
    overdue_flag = np.zeros(n, dtype=float)
    if purchase_orders.empty:
        return in_transit, overdue_flag

    po = purchase_orders.copy()
    po["medicine_id"] = po["medicine_id"].astype(str)
    po["order_date"] = pd.to_datetime(po["order_date"]).dt.normalize()
    po["expected_delivery_date"] = pd.to_datetime(po["expected_delivery_date"]).dt.normalize()
    po["actual_delivery_date"] = pd.to_datetime(po["actual_delivery_date"], errors="coerce").dt.normalize()
    po = po[po["status"] != "cancelled"]

    po_by_med = {mid: grp for mid, grp in po.groupby("medicine_id", sort=False)}
    for mid, idxs in base_df.groupby("medicine_id", sort=False).groups.items():
        grp_po = po_by_med.get(str(mid))
        if grp_po is None or grp_po.empty:
            continue
        idx_arr = np.asarray(idxs, dtype=int)
        dates_np = base_df.loc[idx_arr, "record_date"].to_numpy(dtype="datetime64[ns]")
        ord_d = grp_po["order_date"].to_numpy(dtype="datetime64[ns]")
        exp_d = grp_po["expected_delivery_date"].to_numpy(dtype="datetime64[ns]")
        act_d = grp_po["actual_delivery_date"].to_numpy(dtype="datetime64[ns]")
        qty = grp_po["ordered_quantity"].to_numpy(dtype=float)

        # Broadcast (n_dates, n_pos) — tiny per medicine (~35 POs x ~730 days)
        is_open = (ord_d[None, :] <= dates_np[:, None]) & (
            np.isnat(act_d[None, :]) | (act_d[None, :] > dates_np[:, None])
        )
        in_transit[idx_arr] = is_open @ qty
        is_overdue = is_open & (exp_d[None, :] < dates_np[:, None])
        overdue_flag[idx_arr] = is_overdue.any(axis=1).astype(float)

    return in_transit, overdue_flag


def build_expanding_window_forecasts(
    demand_df: pd.DataFrame,
    *,
    warmup_days: int = 180,
    block_days: int = 60,
    horizons: tuple[int, ...] = SHORTAGE_HORIZONS,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate strictly leakage-safe historical demand forecasts using expanding cutoffs.

    For each chronological block ``[c_i, c_{i+1})`` starting after ``warmup_days``:
      1. Trains a LightGBM demand regressor ONLY on dates ``< c_i``.
      2. For each origin date ``t`` inside ``[c_i, c_{i+1})``, generates recursive
         demand forecasts for ``t+1 .. t+max(horizons)`` using ONLY observed demand ``<= t``.
    Dates strictly before ``c_0`` receive causal trailing 14-day moving average
    forecasts (no future training data).
    """
    work = demand_df[["medicine_id", "record_date", "requested_quantity"]].copy()
    work["medicine_id"] = work["medicine_id"].astype(str)
    work["record_date"] = pd.to_datetime(work["record_date"]).dt.normalize()
    work["requested_quantity"] = work["requested_quantity"].astype(float)
    work = work.sort_values(["medicine_id", "record_date"]).reset_index(drop=True)

    unique_dates = sorted(work["record_date"].unique())
    n_dates = len(unique_dates)
    max_h = max(horizons)

    # Pre-index values per medicine for fast slicing
    med_ids = sorted(work["medicine_id"].unique().tolist())
    series_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mid, grp in work.groupby("medicine_id", sort=True):
        series_map[str(mid)] = (
            grp["record_date"].to_numpy(dtype="datetime64[ns]"),
            grp["requested_quantity"].to_numpy(dtype=float),
        )

    out_chunks: list[pd.DataFrame] = []

    # Causal warm-up fallback before first LightGBM block cutoff
    first_cutoff_idx = min(warmup_days, n_dates)
    if first_cutoff_idx > 0:
        warm_rows = []
        for mid in med_ids:
            d_arr, v_arr = series_map[mid]
            for i in range(first_cutoff_idx):
                start_w = max(0, i - 13)
                ma14 = float(np.mean(v_arr[start_w : i + 1]))
                row = {"medicine_id": mid, "record_date": pd.Timestamp(d_arr[i])}
                for h in horizons:
                    row[f"forecast_demand_{h}d"] = round(ma14 * h, 3)
                warm_rows.append(row)
        out_chunks.append(pd.DataFrame(warm_rows))

    # Expanding-window blocks starting at warmup_days
    encoder = fit_medicine_encoder(med_ids)
    all_feat_df, _ = build_demand_features(work, medicine_to_code=encoder, drop_na_lags=True)

    block_start_idx = first_cutoff_idx
    while block_start_idx < n_dates:
        block_end_idx = min(n_dates, block_start_idx + block_days)
        cutoff_ts = pd.Timestamp(unique_dates[block_start_idx])

        # Fit strictly on observations BEFORE cutoff_ts
        tr_df = all_feat_df[all_feat_df["record_date"] < cutoff_ts]
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.5,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            tr_df[DEMAND_FEATURE_COLUMNS],
            tr_df["requested_quantity"],
            categorical_feature=["medicine_code"],
        )
        forecaster = LightGBMDemandForecaster(
            model=model,
            medicine_to_code=encoder,
            feature_columns=DEMAND_FEATURE_COLUMNS,
        )

        # Vectorized recursive rollout for all (medicine, date) in this block
        histories: list[np.ndarray] = []
        origin_dates: list[pd.Timestamp] = []
        batch_mids: list[str] = []
        for mid in med_ids:
            d_arr, v_arr = series_map[mid]
            for idx in range(block_start_idx, block_end_idx):
                histories.append(v_arr[: idx + 1])
                origin_dates.append(pd.Timestamp(d_arr[idx]))
                batch_mids.append(mid)

        pred_mat = forecaster.predict_batch_horizons(histories, origin_dates, batch_mids, horizon_days=max_h)
        block_df = pd.DataFrame(
            {
                "medicine_id": batch_mids,
                "record_date": origin_dates,
            }
        )
        for h in horizons:
            block_df[f"forecast_demand_{h}d"] = np.round(pred_mat[:, :h].sum(axis=1), 3)
        out_chunks.append(block_df)
        block_start_idx = block_end_idx

    return pd.concat(out_chunks, ignore_index=True).sort_values(
        ["medicine_id", "record_date"]
    ).reset_index(drop=True)


def build_shortage_feature_table(
    data: dict[str, pd.DataFrame],
    *,
    forecast_df: pd.DataFrame | None = None,
    horizons: tuple[int, ...] = SHORTAGE_HORIZONS,
    include_targets: bool = True,
) -> pd.DataFrame:
    """Assemble the complete cutoff-safe medicine-date feature table (and optional targets).

    Handles zero-stock, zero-demand, and missing supplier metadata gracefully.
    """
    meds = data["medicines"].copy()
    sups = data["suppliers"].copy()
    dem = data["demand_history"].copy()
    inv = data["inventory_history"].copy()
    pos = data["purchase_orders"].copy()
    so = data["stockout_events"].copy()

    meds["medicine_id"] = meds["medicine_id"].astype(str)
    meds["primary_supplier_id"] = meds["primary_supplier_id"].astype(str)
    dem["medicine_id"] = dem["medicine_id"].astype(str)
    dem["record_date"] = pd.to_datetime(dem["record_date"]).dt.normalize()
    inv["medicine_id"] = inv["medicine_id"].astype(str)
    inv["record_date"] = pd.to_datetime(inv["record_date"]).dt.normalize()

    # Merge inventory and demand (end-of-day cutoff snapshot on day t)
    panel = inv.merge(
        dem[["medicine_id", "record_date", "requested_quantity", "unmet_demand"]],
        on=["medicine_id", "record_date"],
        how="inner",
    )
    panel = panel.merge(
        meds[["medicine_id", "primary_supplier_id", "is_critical"]],
        on="medicine_id",
        how="left",
    )

    # Supplier master metadata (left join so missing supplier is handled gracefully)
    if not sups.empty:
        sups["supplier_id"] = sups["supplier_id"].astype(str)
        panel = panel.merge(
            sups[["supplier_id", "expected_lead_time_days"]],
            left_on="primary_supplier_id",
            right_on="supplier_id",
            how="left",
        )
    else:
        panel["expected_lead_time_days"] = np.nan

    panel["supplier_missing"] = panel["expected_lead_time_days"].isna().astype(float)
    panel["expected_lead_time_days"] = (
        panel["expected_lead_time_days"].fillna(DEFAULT_LEAD_TIME_DAYS).astype(float)
    )
    panel["is_critical"] = panel["is_critical"].fillna(False).astype(float)

    panel = panel.sort_values(["medicine_id", "record_date"]).reset_index(drop=True)

    # Trailing demand features using [t-w+1 .. t] (known at end of day t)
    dem_grp = panel.groupby("medicine_id")["requested_quantity"]
    for w in (7, 14, 30):
        panel[f"avg_demand_{w}"] = (
            dem_grp.rolling(window=w, min_periods=1).mean().reset_index(level=0, drop=True)
        )
    std_14 = (
        dem_grp.rolling(window=14, min_periods=2).std(ddof=1).fillna(0.0).reset_index(level=0, drop=True)
    )
    panel["demand_growth_rate"] = (
        (panel["avg_demand_7"] - panel["avg_demand_30"]) / (panel["avg_demand_30"] + 1.0)
    )
    panel["demand_volatility"] = std_14 / (panel["avg_demand_14"] + 1.0)
    panel["recent_demand_trend"] = (
        (panel["avg_demand_7"] - panel["avg_demand_14"]) / (panel["avg_demand_14"] + 1.0)
    )

    # Available stock and coverage days (safe zero-demand and zero-stock handling)
    panel["available_stock"] = panel["available_stock"].astype(float)
    avg14 = panel["avg_demand_14"].to_numpy(dtype=float)
    avail = panel["available_stock"].to_numpy(dtype=float)
    coverage = np.where(
        avg14 > 0.0,
        avail / np.maximum(avg14, 1e-9),
        np.where(avail > 0.0, COVERAGE_CAP_DAYS, 0.0),
    )
    panel["stock_coverage_days"] = np.clip(coverage, 0.0, COVERAGE_CAP_DAYS)

    # Historical supplier delivery metrics (strictly actual_delivery_date <= t)
    unique_dates = np.sort(panel["record_date"].unique())
    unique_suppliers = sorted(panel["primary_supplier_id"].dropna().astype(str).unique().tolist())
    sup_hist = _compute_supplier_history_features(unique_dates, pos, unique_suppliers)
    panel = panel.merge(
        sup_hist,
        left_on=["primary_supplier_id", "record_date"],
        right_on=["supplier_id", "record_date"],
        how="left",
        suffixes=("", "_suphist"),
    )
    panel["supplier_delay_rate"] = panel["supplier_delay_rate"].fillna(0.0).astype(float)
    panel["supplier_delivery_reliability"] = (
        panel["supplier_delivery_reliability"].fillna(1.0).astype(float)
    )
    panel["supplier_avg_delay_days"] = panel["supplier_avg_delay_days"].fillna(0.0).astype(float)

    # Historical medicine shortage frequency over trailing 90 days (<= t)
    panel["is_stockout_day_feat"] = (panel["unmet_demand"] > 0).astype(float)
    panel["historical_shortage_freq_90d"] = (
        panel.groupby("medicine_id")["is_stockout_day_feat"]
        .rolling(window=90, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Incoming open PO quantities & overdue flags known at end of day t
    in_transit, overdue = _compute_incoming_po_features(panel, pos)
    panel["incoming_po_quantity"] = in_transit
    panel["has_overdue_open_po"] = overdue

    # Days since last stock receipt (<= t)
    days_since_list = np.full(len(panel), DAYS_SINCE_RECEIPT_CAP, dtype=float)
    for _, idxs in panel.groupby("medicine_id", sort=False).groups.items():
        idx_arr = np.asarray(idxs, dtype=int)
        rec = panel.loc[idx_arr, "received_quantity"].to_numpy(dtype=float)
        counter = DAYS_SINCE_RECEIPT_CAP
        out = np.empty(len(idx_arr), dtype=float)
        for j, r in enumerate(rec):
            if r > 0:
                counter = 0.0
            else:
                counter = min(DAYS_SINCE_RECEIPT_CAP, counter + 1.0)
            out[j] = counter
        days_since_list[idx_arr] = out
    panel["days_since_last_receipt"] = days_since_list

    # Derived ratios
    panel["stock_to_lead_time_ratio"] = panel["stock_coverage_days"] / np.maximum(
        panel["expected_lead_time_days"], 1.0
    )
    inv_pos = panel["available_stock"].to_numpy(dtype=float) + panel["incoming_po_quantity"].to_numpy(dtype=float)
    inv_pos_cov = np.where(
        avg14 > 0.0,
        inv_pos / np.maximum(avg14, 1e-9),
        np.where(inv_pos > 0.0, COVERAGE_CAP_DAYS, 0.0),
    )
    panel["inventory_position_coverage_days"] = np.clip(inv_pos_cov, 0.0, COVERAGE_CAP_DAYS)

    # Calendar features known at cutoff t
    panel["day_of_week"] = panel["record_date"].dt.dayofweek.astype(float)
    panel["month"] = panel["record_date"].dt.month.astype(float)

    # Merge leakage-safe demand forecasts (or fallback to causal avg_demand_14 * H)
    if forecast_df is not None and not forecast_df.empty:
        fc = forecast_df.copy()
        fc["medicine_id"] = fc["medicine_id"].astype(str)
        fc["record_date"] = pd.to_datetime(fc["record_date"]).dt.normalize()
        keep_cols = ["medicine_id", "record_date"] + [
            f"forecast_demand_{h}d" for h in horizons if f"forecast_demand_{h}d" in fc.columns
        ]
        panel = panel.merge(fc[keep_cols], on=["medicine_id", "record_date"], how="left")

    for h in horizons:
        col = f"forecast_demand_{h}d"
        if col not in panel.columns:
            panel[col] = panel["avg_demand_14"] * float(h)
        else:
            panel[col] = panel[col].fillna(panel["avg_demand_14"] * float(h)).astype(float)
        fc_vals = np.maximum(panel[col].to_numpy(dtype=float), 0.0)
        safe_div = np.divide(
            avail, fc_vals, out=np.zeros_like(avail, dtype=float), where=fc_vals > 0.0
        )
        ratio = np.where(
            fc_vals > 0.0,
            safe_div,
            np.where(avail > 0.0, 10.0, 0.0),
        )
        panel[f"forecast_coverage_ratio_{h}d"] = np.clip(ratio, 0.0, 10.0)

    if include_targets:
        targets = generate_shortage_targets(panel, so, dem, horizons=horizons)
        target_cols = [f"stockout_{h}d" for h in horizons]
        panel = panel.merge(
            targets[["medicine_id", "record_date", *target_cols]],
            on=["medicine_id", "record_date"],
            how="inner",
        )

    drop_helpers = [c for c in ("supplier_id", "supplier_id_suphist", "is_stockout_day_feat") if c in panel.columns]
    if drop_helpers:
        panel = panel.drop(columns=drop_helpers)

    return panel.sort_values(["medicine_id", "record_date"]).reset_index(drop=True)


def purged_chronological_split(
    df: pd.DataFrame,
    *,
    horizon_days: int,
    train_start_date: str | pd.Timestamp,
    val_start_date: str | pd.Timestamp,
    test_start_date: str | pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train / validation / test with horizon-length purging at boundaries.

    Purging ensures no training label window ``[t+1, t+H]`` overlaps validation
    dates, and no validation label window overlaps test dates.
    """
    target_col = f"stockout_{horizon_days}d"
    work = df.dropna(subset=[target_col]).copy()
    work["record_date"] = pd.to_datetime(work["record_date"]).dt.normalize()

    tr_start = pd.Timestamp(train_start_date).normalize()
    v_start = pd.Timestamp(val_start_date).normalize()
    te_start = pd.Timestamp(test_start_date).normalize()

    purge_gap = pd.Timedelta(days=horizon_days)

    train_df = work[
        (work["record_date"] >= tr_start) & (work["record_date"] + purge_gap < v_start)
    ].sort_values(["medicine_id", "record_date"]).reset_index(drop=True)
    val_df = work[
        (work["record_date"] >= v_start) & (work["record_date"] + purge_gap < te_start)
    ].sort_values(["medicine_id", "record_date"]).reset_index(drop=True)
    test_df = work[work["record_date"] >= te_start].sort_values(
        ["medicine_id", "record_date"]
    ).reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(f"Purged split for horizon {horizon_days}d produced an empty split.")

    assert train_df["record_date"].max() + purge_gap < val_df["record_date"].min()
    assert val_df["record_date"].max() + purge_gap < test_df["record_date"].min()
    return train_df, val_df, test_df
