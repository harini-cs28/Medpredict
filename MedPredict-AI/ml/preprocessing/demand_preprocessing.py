"""PostgreSQL data extraction and time-series preprocessing for demand forecasting.

Strictly reads ``requested_quantity`` (uncensored demand) and excludes
``unmet_demand``, ``dispensed_quantity``, ``is_surge_day``, and ``stockout_events``
so demand forecasting never depends on stockout labels or future indicators.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models import DemandHistory, Medicine

REQUIRED_DEMAND_COLUMNS = ("medicine_id", "record_date", "requested_quantity")


def load_demand_history_from_db(
    session: Session,
    medicine_id: str | None = None,
    as_of_date: Any | None = None,
) -> pd.DataFrame:
    """Load historical daily demand records from PostgreSQL (read-only)."""
    stmt = (
        select(
            DemandHistory.medicine_id,
            DemandHistory.record_date,
            DemandHistory.requested_quantity,
            Medicine.medicine_name,
            Medicine.category,
        )
        .join(Medicine, Medicine.medicine_id == DemandHistory.medicine_id)
        .order_by(DemandHistory.medicine_id.asc(), DemandHistory.record_date.asc())
    )
    if medicine_id is not None:
        stmt = stmt.where(DemandHistory.medicine_id == medicine_id)
    if as_of_date is not None:
        stmt = stmt.where(DemandHistory.record_date <= as_of_date)

    rows = session.execute(stmt).all()
    if not rows:
        return pd.DataFrame(
            columns=[
                "medicine_id",
                "record_date",
                "requested_quantity",
                "medicine_name",
                "category",
            ]
        )

    return pd.DataFrame(
        rows,
        columns=[
            "medicine_id",
            "record_date",
            "requested_quantity",
            "medicine_name",
            "category",
        ],
    )


def preprocess_demand_series(
    df: pd.DataFrame,
    *,
    fill_missing_dates: bool = True,
    fill_value: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, chronologically sort, and regularize medicine-level daily demand series.

    Preserves legitimate zero-demand days. Optionally inserts missing calendar
    dates per medicine filled with ``fill_value`` (default 0.0) and marks them
    with ``is_missing_filled = True`` for auditability.
    """
    missing_cols = [c for c in REQUIRED_DEMAND_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Demand DataFrame missing required columns: {missing_cols}")

    if df.empty:
        out = df.copy()
        out["is_missing_filled"] = pd.Series(dtype=bool)
        return out, {
            "n_rows_input": 0,
            "n_rows_output": 0,
            "n_medicines": 0,
            "missing_dates_filled": 0,
            "zero_demand_days": 0,
            "start_date": None,
            "end_date": None,
        }

    work = df.copy()
    work["medicine_id"] = work["medicine_id"].astype(str)
    work["record_date"] = pd.to_datetime(work["record_date"]).dt.normalize()
    work["requested_quantity"] = pd.to_numeric(work["requested_quantity"], errors="raise").astype(float)

    if work["requested_quantity"].isna().any():
        raise ValueError("Demand series contains null requested_quantity values.")
    if (work["requested_quantity"] < 0).any():
        raise ValueError("Demand series contains negative requested_quantity values.")

    if work.duplicated(subset=["medicine_id", "record_date"]).any():
        dups = work[work.duplicated(subset=["medicine_id", "record_date"], keep=False)]
        sample = dups[["medicine_id", "record_date"]].head(3).to_dict(orient="records")
        raise ValueError(f"Duplicate (medicine_id, record_date) rows detected: {sample}")

    extra_cols = [c for c in ("medicine_name", "category") if c in work.columns]
    work = work.sort_values(["medicine_id", "record_date"]).reset_index(drop=True)

    missing_filled_total = 0
    processed_groups: list[pd.DataFrame] = []

    for med_id, grp in work.groupby("medicine_id", sort=True):
        grp = grp.sort_values("record_date").reset_index(drop=True)
        meta = {col: grp[col].iloc[0] for col in extra_cols}

        if fill_missing_dates:
            full_idx = pd.date_range(
                grp["record_date"].min(), grp["record_date"].max(), freq="D"
            )
            reindexed = grp.set_index("record_date").reindex(full_idx)
            was_missing = reindexed["requested_quantity"].isna()
            missing_count = int(was_missing.sum())
            missing_filled_total += missing_count

            reindexed.index.name = "record_date"
            reindexed = reindexed.reset_index()
            reindexed["medicine_id"] = med_id
            reindexed["requested_quantity"] = reindexed["requested_quantity"].fillna(fill_value).astype(float)
            reindexed["is_missing_filled"] = was_missing.to_numpy(dtype=bool)
            for col, val in meta.items():
                reindexed[col] = val
            processed_groups.append(reindexed)
        else:
            grp = grp.copy()
            grp["is_missing_filled"] = False
            processed_groups.append(grp)

    result = pd.concat(processed_groups, ignore_index=True)
    result = result.sort_values(["medicine_id", "record_date"]).reset_index(drop=True)

    summary = {
        "n_rows_input": int(len(df)),
        "n_rows_output": int(len(result)),
        "n_medicines": int(result["medicine_id"].nunique()),
        "missing_dates_filled": int(missing_filled_total),
        "zero_demand_days": int((result["requested_quantity"] == 0).sum()),
        "start_date": result["record_date"].min().date().isoformat(),
        "end_date": result["record_date"].max().date().isoformat(),
    }
    return result, summary
