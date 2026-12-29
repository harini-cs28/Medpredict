"""Phase 5 unit and integration tests for early medicine shortage classification."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.database.session import check_database_health, get_session_factory
from backend.app.ml.shortage_service import (
    get_shortage_model_metadata,
    load_shortage_artifacts,
    predict_shortage_batch,
    predict_shortage_for_medicine,
)
from ml.evaluation.classification_metrics import (
    classify_risk_level,
    evaluate_binary_predictions,
    rule_based_baseline_scores,
)
from ml.features.shortage_features import (
    build_shortage_feature_table,
    feature_columns_for_horizon,
    generate_shortage_targets,
    purged_chronological_split,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"


def _synthetic_mini_data(
    *,
    num_days: int = 45,
    demand_vals: list[int] | None = None,
    stock_vals: list[int] | None = None,
    include_supplier: bool = True,
    stockout_days_idx: list[int] | None = None,
) -> dict[str, pd.DataFrame]:
    start = date(2025, 1, 1)
    dates = [start + timedelta(days=i) for i in range(num_days)]
    dem_vals = demand_vals if demand_vals is not None else [10] * num_days
    stk_vals = stock_vals if stock_vals is not None else [100] * num_days
    so_set = set(stockout_days_idx or [])

    medicines = pd.DataFrame(
        [
            {
                "medicine_id": "MED-T1",
                "medicine_name": "Test Med",
                "category": "Test",
                "is_critical": True,
                "primary_supplier_id": "SUP-T1",
                "reorder_point": 50,
                "target_stock_level": 200,
                "safety_stock_days": 3.0,
            }
        ]
    )
    suppliers = (
        pd.DataFrame(
            [
                {
                    "supplier_id": "SUP-T1",
                    "supplier_name": "Test Supplier",
                    "expected_lead_time_days": 5,
                    "reliability_score": 85.0,
                    "is_active": True,
                }
            ]
        )
        if include_supplier
        else pd.DataFrame(
            columns=["supplier_id", "supplier_name", "expected_lead_time_days", "reliability_score", "is_active"]
        )
    )
    demand_history = pd.DataFrame(
        [
            {
                "medicine_id": "MED-T1",
                "record_date": d,
                "requested_quantity": dem_vals[i],
                "dispensed_quantity": max(0, dem_vals[i] - (2 if i in so_set else 0)),
                "unmet_demand": 2 if i in so_set else 0,
            }
            for i, d in enumerate(dates)
        ]
    )
    inventory_history = pd.DataFrame(
        [
            {
                "medicine_id": "MED-T1",
                "record_date": d,
                "opening_stock": stk_vals[i],
                "received_quantity": 50 if i == 5 else 0,
                "dispensed_quantity": demand_history.loc[i, "dispensed_quantity"],
                "damaged_quantity": 0,
                "closing_stock": stk_vals[i],
                "reserved_stock": 0,
                "available_stock": stk_vals[i],
            }
            for i, d in enumerate(dates)
        ]
    )
    purchase_orders = pd.DataFrame(
        [
            {
                "po_id": "PO-T1",
                "supplier_id": "SUP-T1",
                "medicine_id": "MED-T1",
                "order_date": dates[2],
                "expected_lead_time_days": 5,
                "expected_delivery_date": dates[7],
                "actual_delivery_date": dates[10],  # delayed by 3 days (arrives day 10)
                "ordered_quantity": 100,
                "received_quantity": 60,  # partial!
                "delay_days": 3,
                "is_delayed": True,
                "is_partial": True,
                "status": "partial",
            }
        ]
    )
    stockout_events = pd.DataFrame(
        [
            {
                "event_id": f"SO-T{i}",
                "medicine_id": "MED-T1",
                "event_date": dates[i],
                "unmet_demand": 2,
                "stockout_type": "full_stockout",
            }
            for i in sorted(so_set)
        ],
        columns=["event_id", "medicine_id", "event_date", "unmet_demand", "stockout_type"],
    )
    return {
        "medicines": medicines,
        "suppliers": suppliers,
        "demand_history": demand_history,
        "inventory_history": inventory_history,
        "purchase_orders": purchase_orders,
        "stockout_events": stockout_events,
    }


def test_target_label_generation_and_incomplete_windows() -> None:
    # Stockout strictly on day index 20 (2025-01-21)
    data = _synthetic_mini_data(num_days=40, stockout_days_idx=[20])
    panel = data["inventory_history"][["medicine_id", "record_date"]]
    targets = generate_shortage_targets(panel, data["stockout_events"], data["demand_history"], horizons=(7, 14, 30))

    # Day index 20 itself MUST NOT trigger label at day 20 (horizon is strictly [t+1, t+H])
    assert targets.loc[20, "stockout_7d"] == 0.0
    # Day indices 13..19 have day 20 in [t+1, t+7] -> label = 1
    assert (targets.loc[13:19, "stockout_7d"] == 1.0).all()
    # Day index 12 has [13..19] -> label = 0
    assert targets.loc[12, "stockout_7d"] == 0.0
    # Day index 6 has [7..20] -> stockout_14d = 1, stockout_7d = 0
    assert targets.loc[6, "stockout_14d"] == 1.0
    assert targets.loc[6, "stockout_7d"] == 0.0
    # Incomplete future windows are NaN
    assert targets["stockout_7d"].iloc[-7:].isna().all()
    assert targets["stockout_14d"].iloc[-14:].isna().all()
    assert targets["stockout_30d"].iloc[-30:].isna().all()
    assert targets["stockout_7d"].iloc[:-7].notna().all()


def test_no_future_data_leakage_in_shortage_features() -> None:
    data_a = _synthetic_mini_data(num_days=45, stockout_days_idx=[25])
    # Mutate future delivery outcome (PO-T1 ordered day 2, arrives day 10) and future stock/demand after day 8
    data_b = {k: v.copy() for k, v in data_a.items()}
    cutoff = date(2025, 1, 9)  # day index 8
    mask_dem = data_b["demand_history"]["record_date"] > cutoff
    data_b["demand_history"].loc[mask_dem, "requested_quantity"] = 500
    data_b["demand_history"].loc[mask_dem, "unmet_demand"] = 500
    data_b["inventory_history"].loc[mask_dem, "available_stock"] = 0
    # Mutate future PO delivery outcome that happens on day 10 (> cutoff day 8)
    data_b["purchase_orders"].loc[0, "actual_delivery_date"] = date(2025, 1, 25)
    data_b["purchase_orders"].loc[0, "is_delayed"] = False
    data_b["purchase_orders"].loc[0, "delay_days"] = 0
    data_b["purchase_orders"].loc[0, "received_quantity"] = 1  # must NOT leak into incoming_po_quantity

    feat_a = build_shortage_feature_table(data_a, include_targets=False)
    feat_b = build_shortage_feature_table(data_b, include_targets=False)
    cols = feature_columns_for_horizon(7)

    sub_a = feat_a[feat_a["record_date"] <= pd.Timestamp(cutoff)][cols].reset_index(drop=True)
    sub_b = feat_b[feat_b["record_date"] <= pd.Timestamp(cutoff)][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(sub_a, sub_b)

    # Confirm day 8 sees ordered_quantity=100 in transit and NOT future delay rate!
    row_8 = feat_a.loc[8]
    assert row_8["incoming_po_quantity"] == 100.0
    assert row_8["has_overdue_open_po"] == 1.0  # expected day 7 < day 8
    assert row_8["supplier_delay_rate"] == 0.0   # PO hasn't arrived yet on day 8!


def test_zero_stock_zero_demand_and_missing_supplier_edge_cases() -> None:
    data = _synthetic_mini_data(
        num_days=40,
        demand_vals=[0] * 40,
        stock_vals=[0] * 40,
        include_supplier=False,
    )
    feat = build_shortage_feature_table(data, include_targets=False)
    cols = feature_columns_for_horizon(7)
    assert not feat[cols].isna().any().any()
    assert (feat["available_stock"] == 0.0).all()
    assert (feat["stock_coverage_days"] == 0.0).all()
    assert (feat["supplier_missing"] == 1.0).all()
    assert (feat["expected_lead_time_days"] == 7.0).all()


def test_purged_chronological_split_has_zero_label_overlap() -> None:
    data = _synthetic_mini_data(num_days=120, stockout_days_idx=[30, 70, 105])
    feat = build_shortage_feature_table(data, include_targets=True)
    tr, va, te = purged_chronological_split(
        feat,
        horizon_days=7,
        train_start_date="2025-01-01",
        val_start_date="2025-02-20",
        test_start_date="2025-03-25",
    )
    assert tr["record_date"].max() + pd.Timedelta(days=7) < va["record_date"].min()
    assert va["record_date"].max() + pd.Timedelta(days=7) < te["record_date"].min()


def test_rule_based_baseline_and_classification_metrics() -> None:
    cov = np.array([2.0, 5.0, 12.0, 20.0])
    lt = np.array([5.0, 5.0, 5.0, 5.0])
    alerts, scores = rule_based_baseline_scores(cov, lt, safety_buffer_days=3.0)
    assert list(alerts) == [1, 1, 0, 0]
    assert scores[0] > scores[1] > 0.5 >= scores[2] > scores[3]

    yt = np.array([1, 1, 0, 0])
    metrics = evaluate_binary_predictions(yt, scores, threshold=0.50)
    assert metrics["recall"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
    assert classify_risk_level(0.25) == "Low"
    assert classify_risk_level(0.45) == "Medium"
    assert classify_risk_level(0.70) == "High"
    assert classify_risk_level(0.85) == "Critical"


def test_shortage_artifacts_and_prediction_service() -> None:
    if not (ARTIFACTS_DIR / "latest_shortage_model.json").exists():
        pytest.skip("Shortage classifier artifacts not yet trained.")

    bundle = load_shortage_artifacts()
    assert set(bundle["models_by_horizon"].keys()) == {7, 14, 30}

    meta = get_shortage_model_metadata()
    assert meta["is_synthetic"] is True
    for h in ("7", "14", "30"):
        assert h in meta["horizons"]
        hr = meta["horizons"][h]
        assert hr["split"]["train_end_date"] < hr["split"]["val_start_date"]
        assert hr["split"]["val_end_date"] < hr["split"]["test_start_date"]
        assert hr["rule_based_baseline"]["pr_auc"] is not None

    if not check_database_health()["connected"]:
        pytest.skip("Live PostgreSQL not connected for shortage prediction service test.")

    session_factory = get_session_factory()
    with session_factory() as session:
        for h in (7, 14, 30):
            for mt in ("lgbm", "logreg"):
                res = predict_shortage_for_medicine(session, "MED-001", horizon_days=h, model_type=mt)
                assert res["medicine_id"] == "MED-001"
                assert res["horizon_days"] == h
                assert 0.0 <= res["shortage_probability"] <= 1.0
                assert res["risk_level"] in {"Low", "Medium", "High", "Critical"}
                assert res["model_version"] == bundle["model_version"]
                assert res["is_synthetic"] is True

        batch = predict_shortage_batch(session, horizon_days=7, model_type="lgbm")
        assert len(batch) == 50
        # Sorted descending by shortage probability
        probs = [r["shortage_probability"] for r in batch]
        assert probs == sorted(probs, reverse=True)

        with pytest.raises(ValueError, match="Unsupported horizon_days"):
            predict_shortage_for_medicine(session, "MED-001", horizon_days=10)
        with pytest.raises(ValueError, match="Unsupported model_type"):
            predict_shortage_for_medicine(session, "MED-001", horizon_days=7, model_type="xgboost")
        with pytest.raises(ValueError, match="Insufficient PostgreSQL data"):
            predict_shortage_for_medicine(session, "MED-NONEXISTENT", horizon_days=7)
