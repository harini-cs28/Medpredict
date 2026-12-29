"""Phase 3 tests: schema metadata, Alembic SQL generation, CSV normalization, and live PostgreSQL checks.

Live PostgreSQL tests run automatically when backend/.env (or DATABASE_URL) is
configured and reachable. They are skipped with a clear diagnostic message—never
faked as passing—when PostgreSQL credentials are unavailable.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from backend.app.core.config import Settings, get_settings
from backend.app.database.base import Base
from backend.app.database.models import (
    InventoryHistory,
    Medicine,
    ShortagePrediction,
    Supplier,
)
from backend.app.database.seed import (
    IMPORT_ORDER,
    import_synthetic_csvs,
    load_csv_records,
    verify_database_integrity,
)
from backend.app.database.session import check_database_health, get_session_factory
from backend.app.main import app

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
DATA_DIR = PROJECT_ROOT / "ml" / "data" / "generated"


def _db_available() -> tuple[bool, str]:
    health = check_database_health()
    return bool(health["connected"]), str(health.get("error") or "")


def test_config_masks_password_and_requires_psycopg() -> None:
    s = Settings(database_url="postgresql+psycopg://user:s3cr3t_pass@localhost:5432/medpredict_ai")
    masked = s.masked_database_url()
    assert "s3cr3t_pass" not in masked
    assert "postgresql+psycopg://" in masked
    assert s.validate_database_url().startswith("postgresql+psycopg://")

    bad = Settings(database_url="sqlite:///local.db")
    with pytest.raises(RuntimeError, match="postgresql\\+psycopg://"):
        bad.validate_database_url()


def test_orm_metadata_defines_all_seven_tables_and_constraints() -> None:
    expected_tables = {
        "suppliers",
        "medicines",
        "demand_history",
        "inventory_history",
        "purchase_orders",
        "stockout_events",
        "shortage_predictions",
    }
    assert expected_tables == set(Base.metadata.tables.keys())

    # Verify foreign keys exist on child tables
    assert len(Base.metadata.tables["medicines"].foreign_keys) == 1
    assert len(Base.metadata.tables["demand_history"].foreign_keys) == 1
    assert len(Base.metadata.tables["inventory_history"].foreign_keys) == 1
    assert len(Base.metadata.tables["purchase_orders"].foreign_keys) == 2
    assert len(Base.metadata.tables["stockout_events"].foreign_keys) == 1
    assert len(Base.metadata.tables["shortage_predictions"].foreign_keys) == 1

    # Verify inventory balance check constraints are declared in SQL metadata
    inv_checks = " ".join(
        str(c.sqltext) for c in Base.metadata.tables["inventory_history"].constraints if hasattr(c, "sqltext")
    )
    assert "closing_stock = opening_stock + received_quantity - dispensed_quantity - damaged_quantity" in inv_checks
    assert "available_stock = closing_stock - reserved_stock" in inv_checks


def test_alembic_offline_upgrade_sql_generates_all_tables() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head", "--sql"],
        cwd=BACKEND_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Alembic offline SQL failed:\n{result.stderr}"
    sql_out = result.stdout
    for table in (
        "suppliers",
        "medicines",
        "demand_history",
        "inventory_history",
        "purchase_orders",
        "stockout_events",
        "shortage_predictions",
    ):
        assert f"CREATE TABLE {table}" in sql_out, f"Missing CREATE TABLE {table} in migration SQL"


def test_csv_loader_preserves_types_and_nullable_pending_pos() -> None:
    suppliers = load_csv_records("suppliers", DATA_DIR / "suppliers.csv")
    medicines = load_csv_records("medicines", DATA_DIR / "medicines.csv")
    pos = load_csv_records("purchase_orders", DATA_DIR / "purchase_orders.csv")

    assert len(suppliers) == 10
    assert len(medicines) == 50
    assert isinstance(medicines[0]["unit_cost"], Decimal)
    assert isinstance(medicines[0]["is_critical"], bool)

    pending = [p for p in pos if p["status"] == "pending"]
    assert len(pending) > 0
    for p in pending:
        assert p["actual_delivery_date"] is None
        assert p["delay_days"] is None
        assert p["is_delayed"] is None
        assert p["is_partial"] is None
        assert p["received_quantity"] == 0


def test_health_endpoint_reports_real_db_status() -> None:
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"] == "medpredict-ai"
    assert "database" in body
    assert isinstance(body["database"]["connected"], bool)
    # Never expose database password in health response
    pwd_settings = get_settings()
    if pwd_settings.database_url and "@" in pwd_settings.database_url:
        assert "password" not in json.dumps(body).lower() or "***" in json.dumps(body)


def test_live_postgres_connectivity() -> None:
    ok, reason = _db_available()
    if not ok:
        pytest.skip(f"Live PostgreSQL not connected: {reason}")
    client = TestClient(app)
    resp = client.get("/api/health/db")
    assert resp.status_code == 200
    assert resp.json()["connected"] is True


def test_live_postgres_csv_import_and_idempotency() -> None:
    ok, reason = _db_available()
    if not ok:
        pytest.skip(f"Live PostgreSQL not connected: {reason}")

    metadata = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    expected = metadata["row_counts"]

    session_factory = get_session_factory()
    with session_factory() as session:
        # First import (idempotent if already seeded via CLI)
        import_synthetic_csvs(session, DATA_DIR, commit=True)
        # Second import must skip 100% of rows with 0 duplicates added
        second_report = import_synthetic_csvs(session, DATA_DIR, commit=True)
        for table_name, _, _ in IMPORT_ORDER:
            assert second_report[table_name]["inserted"] == 0
            assert second_report[table_name]["total_in_db"] == expected[table_name]

        integrity = verify_database_integrity(session)
        assert integrity["passed"] is True, f"DB integrity issues: {integrity}"


def test_live_postgres_foreign_key_and_balance_constraints() -> None:
    ok, reason = _db_available()
    if not ok:
        pytest.skip(f"Live PostgreSQL not connected: {reason}")

    session_factory = get_session_factory()
    with session_factory() as session:
        # FK integrity: unknown supplier must fail
        bad_med = Medicine(
            medicine_id="MED-BAD-FK",
            medicine_name="Invalid FK Test Med",
            generic_name="Test",
            category="Test",
            dosage_form="Tablet",
            unit_of_measure="units",
            unit_cost=Decimal("1.00"),
            is_critical=False,
            shelf_life_days=365,
            primary_supplier_id="SUP-DOES-NOT-EXIST",
            base_daily_demand=1.0,
            demand_pattern="steady",
            reorder_point=10,
            target_stock_level=20,
            min_order_quantity=10,
            safety_stock_days=2.0,
        )
        session.add(bad_med)
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()

        # CheckConstraint: broken inventory balance must fail
        first_med_id = session.execute(select(Medicine.medicine_id).limit(1)).scalar_one()
        bad_inv = InventoryHistory(
            medicine_id=first_med_id,
            pharmacy_id="PHARM-TEST",
            record_date=date(2020, 1, 1),
            opening_stock=100,
            received_quantity=10,
            dispensed_quantity=5,
            damaged_quantity=0,
            closing_stock=999,  # intentionally wrong
            reserved_stock=0,
            available_stock=999,
            in_transit_quantity=0,
        )
        session.add(bad_inv)
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()

        # UniqueConstraint: duplicate supplier_id must fail
        existing_sup = session.execute(select(Supplier).limit(1)).scalar_one()
        dup_sup = Supplier(
            supplier_id=existing_sup.supplier_id,
            supplier_name="Duplicate Test Supplier",
            region="Test",
            expected_lead_time_days=5,
            delay_probability=0.1,
            mean_delay_days=1.0,
            max_delay_days=3,
            partial_delivery_probability=0.05,
            min_fill_rate=0.8,
            reliability_score=90.0,
        )
        session.add(dup_sup)
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()


def test_live_postgres_transaction_rollback() -> None:
    ok, reason = _db_available()
    if not ok:
        pytest.skip(f"Live PostgreSQL not connected: {reason}")

    session_factory = get_session_factory()
    with session_factory() as session:
        before_sup = int(session.execute(select(func.count()).select_from(Supplier)).scalar_one())
        session.add(
            Supplier(
                supplier_id="SUP-ROLLBACK-TEST",
                supplier_name="Rollback Verification Supplier",
                region="Test",
                expected_lead_time_days=3,
                delay_probability=0.05,
                mean_delay_days=1.0,
                max_delay_days=2,
                partial_delivery_probability=0.02,
                min_fill_rate=0.9,
                reliability_score=95.0,
            )
        )
        session.flush()
        session.rollback()

        after_sup = int(session.execute(select(func.count()).select_from(Supplier)).scalar_one())
        assert after_sup == before_sup

        # Also verify ShortagePrediction constraint rejects invalid probability
        first_med_id = session.execute(select(Medicine.medicine_id).limit(1)).scalar_one()
        session.add(
            ShortagePrediction(
                medicine_id=first_med_id,
                prediction_date=date(2025, 12, 30),
                horizon_days=7,
                shortage_probability=1.5,  # invalid > 1.0
                predicted_label=True,
                risk_level="Critical",
                model_name="test",
                model_version="v0",
                is_simulation=True,
            )
        )
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()
