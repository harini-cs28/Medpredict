"""Phase 7 unit and integration tests for Risk Intelligence, Recommendations, Stockout Estimation, and Scenarios."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from backend.app.database.models import DemandHistory, InventoryHistory, PurchaseOrder
from backend.app.database.session import check_database_health, get_session_factory
from backend.app.main import app
from backend.app.services.recommendation_engine import compute_replenishment_metrics
from backend.app.services.risk_engine import classify_overall_risk
from backend.app.services.stockout_estimator import simulate_stockout_trajectory


def test_risk_classification_boundaries() -> None:
    # Critical: 0 stock with active demand
    cat, _ = classify_overall_risk(
        prob_7d=0.20, prob_14d=0.25, prob_30d=0.30,
        available_stock=0, avg_daily_demand=10.0,
        stock_coverage_days=0.0, expected_lead_time_days=5.0,
        days_until_estimated_stockout=1,
    )
    assert cat == "Critical"

    # Critical: 7d prob >= 0.80
    cat, _ = classify_overall_risk(
        prob_7d=0.82, prob_14d=0.85, prob_30d=0.90,
        available_stock=50, avg_daily_demand=10.0,
        stock_coverage_days=5.0, expected_lead_time_days=4.0,
        days_until_estimated_stockout=5,
    )
    assert cat == "Critical"

    # High: 7d prob in [0.60, 0.80) with coverage >= lead time
    cat, _ = classify_overall_risk(
        prob_7d=0.65, prob_14d=0.68, prob_30d=0.75,
        available_stock=80, avg_daily_demand=10.0,
        stock_coverage_days=8.0, expected_lead_time_days=5.0,
        days_until_estimated_stockout=8,
    )
    assert cat == "High"

    # Moderate: coverage gap > 0 even if probabilities moderate
    cat, _ = classify_overall_risk(
        prob_7d=0.20, prob_14d=0.35, prob_30d=0.50,
        available_stock=60, avg_daily_demand=10.0,
        stock_coverage_days=6.0, expected_lead_time_days=5.0,
        days_until_estimated_stockout=12, safety_buffer_days=3.0,
    )
    assert cat == "Moderate"

    # Low: healthy coverage & low probs
    cat, _ = classify_overall_risk(
        prob_7d=0.05, prob_14d=0.10, prob_30d=0.15,
        available_stock=250, avg_daily_demand=10.0,
        stock_coverage_days=25.0, expected_lead_time_days=5.0,
        days_until_estimated_stockout=None, safety_buffer_days=3.0,
    )
    assert cat == "Low"


def test_stockout_trajectory_and_incoming_po_delay_handling() -> None:
    as_of = date(2025, 12, 30)
    daily_fc = [
        {"date": (as_of + timedelta(days=i)).isoformat(), "day_ahead": i, "predicted_demand": 20.0}
        for i in range(1, 15)
    ]
    open_pos = [
        {
            "po_id": "PO-1",
            "order_date": "2025-12-27",
            "expected_delivery_date": (as_of + timedelta(days=3)).isoformat(),
            "ordered_quantity": 300,
            "is_overdue": False,
        }
    ]
    # Stock 50 depletes at day 3 (demand 60 > 50), unless PO arrives on day 3 (+300 -> 350 > 280)
    nominal = simulate_stockout_trajectory(
        available_stock=50, daily_forecasts=daily_fc, as_of_date=as_of, open_pos=open_pos, delay_shift_days=0
    )
    assert nominal["estimated_stockout_date"] is None

    # If delayed by 2 days (arrives day 5), stock hits 0 on day 3!
    delayed = simulate_stockout_trajectory(
        available_stock=50, daily_forecasts=daily_fc, as_of_date=as_of, open_pos=open_pos, delay_shift_days=2
    )
    assert delayed["days_until_estimated_stockout"] == 3
    assert delayed["estimated_stockout_date"] == (as_of + timedelta(days=3)).isoformat()


def test_replenishment_math_and_zero_demand_edge_case() -> None:
    as_of = date(2025, 12, 30)
    plan = compute_replenishment_metrics(
        available_stock=100,
        confirmed_incoming_stock=50,
        forecast_daily_demand=20.0,
        demand_std_14d=4.0,
        expected_lead_time_days=5.0,
        lead_time_std_days=1.5,
        is_critical=True,
        min_order_quantity=100,
        as_of_date=as_of,
        estimated_stockout_date="2026-01-07",
    )
    assert plan["expected_demand_during_lead_time"] == 100.0
    assert plan["safety_stock"] > 0
    assert plan["reorder_point"] == 100 + plan["safety_stock"]
    assert plan["inventory_position"] == 150
    assert plan["recommended_reorder_quantity"] >= 100
    assert plan["recommended_reorder_date"] == "2026-01-02"  # Jan 7 - 5 days

    # Zero demand edge case
    zero_plan = compute_replenishment_metrics(
        available_stock=0,
        confirmed_incoming_stock=0,
        forecast_daily_demand=0.0,
        demand_std_14d=0.0,
        expected_lead_time_days=7.0,
        lead_time_std_days=0.0,
        is_critical=False,
        min_order_quantity=50,
        as_of_date=as_of,
        estimated_stockout_date=None,
    )
    assert zero_plan["safety_stock"] == 0
    assert zero_plan["reorder_point"] == 0
    assert zero_plan["recommended_reorder_quantity"] == 0
    assert zero_plan["recommended_reorder_date"] is None


def test_api_risk_recommendations_stockout_and_scenarios_live() -> None:
    if not check_database_health()["connected"]:
        pytest.skip("Live PostgreSQL not connected for Phase 7 API tests.")

    client = TestClient(app)

    # 1. GET /api/risk/{medicine_id} with SHAP
    r_one = client.get("/api/risk/MED-001")
    assert r_one.status_code == 200, r_one.text
    b_one = r_one.json()
    assert b_one["medicine_id"] == "MED-001"
    assert b_one["overall_risk_category"] in {"Critical", "High", "Moderate", "Low"}
    assert b_one["shap_explanation"]["available"] is True
    assert b_one["shap_explanation"]["additivity_error"] < 1e-4
    assert b_one["is_synthetic"] is True

    # 2. GET /api/risk (batch)
    r_all = client.get("/api/risk")
    assert r_all.status_code == 200, r_all.text
    b_all = r_all.json()
    assert b_all["total"] == 50
    assert sum(b_all["counts_by_category"].values()) == 50

    # 3. GET /api/stockout-estimates/{medicine_id}
    r_so = client.get("/api/stockout-estimates/MED-001?horizon_days=30")
    assert r_so.status_code == 200, r_so.text
    b_so = r_so.json()
    assert len(b_so["daily_projection"]) == 30
    assert b_so["is_estimated"] is True
    assert b_so["is_guaranteed"] is False

    # 4. GET /api/recommendations/{medicine_id} & /api/recommendations
    r_rec = client.get("/api/recommendations/MED-001")
    assert r_rec.status_code == 200, r_rec.text
    assert r_rec.json()["safety_stock"] >= 0
    assert r_rec.json()["reorder_point"] >= 0

    r_recs = client.get("/api/recommendations")
    assert r_recs.status_code == 200, r_recs.text
    assert r_recs.json()["total"] == 50

    # 5. POST /api/scenarios — demand surge + supplier delay + inventory reduction + non-mutation check
    session_factory = get_session_factory()
    with session_factory() as session:
        before_dem = int(session.execute(select(func.count()).select_from(DemandHistory)).scalar_one())
        before_inv = int(session.execute(select(func.count()).select_from(InventoryHistory)).scalar_one())
        before_po = int(session.execute(select(func.count()).select_from(PurchaseOrder)).scalar_one())

    scen_resp = client.post(
        "/api/scenarios",
        json={
            "medicine_id": "MED-001",
            "horizon_days": 14,
            "demand_increase_pct": 40.0,
            "supplier_delay_days": 5,
            "inventory_reduction_pct": 25.0,
            "additional_incoming_units": 0,
        },
    )
    assert scen_resp.status_code == 200, scen_resp.text
    scen = scen_resp.json()
    assert scen["baseline"]["source_type"] == "forecast_based_baseline"
    assert scen["simulated"]["source_type"] == "user_scenario_assumption"
    assert scen["simulated"]["total_horizon_demand"] > scen["baseline"]["total_horizon_demand"]
    assert scen["simulated"]["available_stock"] <= scen["baseline"]["available_stock"]
    assert scen["simulated"]["shortage_probability"] >= scen["baseline"]["shortage_probability"]

    # Confirm DB counts unchanged after scenario simulation
    with session_factory() as session:
        assert int(session.execute(select(func.count()).select_from(DemandHistory)).scalar_one()) == before_dem
        assert int(session.execute(select(func.count()).select_from(InventoryHistory)).scalar_one()) == before_inv
        assert int(session.execute(select(func.count()).select_from(PurchaseOrder)).scalar_one()) == before_po

    # 6. Validation & 404 checks
    assert client.get("/api/risk/MED-DOES-NOT-EXIST").status_code == 404
    assert client.post("/api/scenarios", json={"medicine_id": "MED-001", "horizon_days": 10}).status_code == 422
    assert client.post("/api/scenarios", json={"medicine_id": "MED-001", "demand_increase_pct": -95}).status_code == 422
