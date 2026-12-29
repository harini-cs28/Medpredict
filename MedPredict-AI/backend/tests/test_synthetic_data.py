"""Tests for Phase 1 scaffold and Phase 2 synthetic pharmacy simulation."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from ml.generators.catalog import MEDICINES, SUPPLIERS, MedicineSpec
from ml.generators.generate_synthetic_data import DEFAULT_OUTPUT_DIR, generate_datasets
from ml.preprocessing.validate_data import validate_data_dir


def test_phase1_health_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"] == "medpredict-ai"
    expected_status = "ok" if body["database"]["connected"] else "degraded"
    assert body["status"] == expected_status


def test_catalog_counts_and_uniqueness() -> None:
    assert len(MEDICINES) == 50
    assert len(SUPPLIERS) == 10
    assert len({m.medicine_id for m in MEDICINES}) == 50
    assert len({s.supplier_id for s in SUPPLIERS}) == 10
    sup_ids = {s.supplier_id for s in SUPPLIERS}
    assert all(m.primary_supplier_id in sup_ids for m in MEDICINES)


def test_generator_reproducibility(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_c = tmp_path / "run_c"

    generate_datasets(seed=123, num_days=60, output_dir=dir_a)
    generate_datasets(seed=123, num_days=60, output_dir=dir_b)
    generate_datasets(seed=999, num_days=60, output_dir=dir_c)

    for name in (
        "medicines.csv",
        "suppliers.csv",
        "demand_history.csv",
        "inventory_history.csv",
        "purchase_orders.csv",
        "stockout_events.csv",
    ):
        assert (dir_a / name).read_text(encoding="utf-8") == (dir_b / name).read_text(encoding="utf-8")

    # Different seed must yield different demand realizations
    dem_a = pd.read_csv(dir_a / "demand_history.csv")
    dem_c = pd.read_csv(dir_c / "demand_history.csv")
    assert not dem_a["requested_quantity"].equals(dem_c["requested_quantity"])


def test_zero_demand_and_zero_inventory_edge_cases(tmp_path: Path) -> None:
    zero_med = MedicineSpec(
        medicine_id="MED-ZERO",
        medicine_name="Zero Demand Test",
        generic_name="TestCompound",
        category="Test",
        dosage_form="Tablet",
        unit_of_measure="units",
        unit_cost=1.0,
        is_critical=False,
        shelf_life_days=365,
        primary_supplier_id="SUP-001",
        base_daily_demand=0.0,
        demand_pattern="slow_mover",
        seasonality_amplitude=0.0,
        seasonality_peak_day=1,
        weekend_factor=1.0,
        volatility=0.01,
        trend_annual_pct=0.0,
        surge_probability_daily=0.0,
        surge_multiplier_min=1.0,
        surge_multiplier_max=1.0,
        damage_rate=0.0,
        safety_stock_days=2.0,
        reorder_buffer_factor=1.0,
        target_cover_days=10.0,
        min_order_quantity=10,
    )
    out = tmp_path / "zero_case"
    datasets = generate_datasets(
        seed=7,
        num_days=45,
        start_date=date(2025, 1, 1),
        medicines=[zero_med],
        suppliers=[SUPPLIERS[0]],
        output_dir=out,
    )
    report = validate_data_dir(out, expected_medicines=1, expected_suppliers=1, expected_days=45)
    assert report.passed, f"Validation failed: {report.errors}"
    assert (datasets["inventory_history"]["closing_stock"] >= 0).all()
    assert (datasets["inventory_history"]["available_stock"] >= 0).all()


def test_validator_detects_corrupted_inventory_balance(tmp_path: Path) -> None:
    out = tmp_path / "corrupt"
    generate_datasets(seed=11, num_days=30, output_dir=out)

    inv_path = out / "inventory_history.csv"
    inv = pd.read_csv(inv_path)
    inv.loc[0, "closing_stock"] += 5
    inv.to_csv(inv_path, index=False)

    report = validate_data_dir(out, expected_medicines=50, expected_suppliers=10, expected_days=30)
    assert not report.passed
    assert any("Inventory formula mismatches" in e for e in report.errors)


def test_validator_detects_leaked_pending_po(tmp_path: Path) -> None:
    out = tmp_path / "leak_po"
    generate_datasets(seed=42, num_days=45, output_dir=out)

    po_path = out / "purchase_orders.csv"
    po = pd.read_csv(po_path)
    pending_idx = po.index[po["status"] == "pending"]
    if len(pending_idx) == 0:
        pytest.skip("No pending POs generated in 45-day fixture")
    po.loc[pending_idx[0], "delay_days"] = 3
    po.to_csv(po_path, index=False)

    report = validate_data_dir(out, expected_medicines=50, expected_suppliers=10, expected_days=45)
    assert not report.passed
    assert any("leak future delay_days" in e for e in report.errors)


def test_full_generated_datasets_valid() -> None:
    if not (DEFAULT_OUTPUT_DIR / "medicines.csv").exists():
        pytest.skip("Full dataset not yet generated; run generate_synthetic_data first.")
    report = validate_data_dir(
        DEFAULT_OUTPUT_DIR,
        expected_medicines=50,
        expected_suppliers=10,
        expected_days=730,
    )
    assert report.passed, f"Full dataset validation errors: {report.errors}"
    assert report.stats["demand_rows"] == 36500
    assert report.stats["inventory_rows"] == 36500
    assert report.stats["stockout_events"] > 0
    assert report.stats["zero_demand_days"] > 0
