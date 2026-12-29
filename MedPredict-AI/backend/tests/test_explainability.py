"""Phase 6 unit and integration tests for SHAP TreeExplainer and model evaluation."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.database.session import check_database_health, get_session_factory
from backend.app.ml.explain_service import explain_medicine_shortage, get_global_shap_importance
from ml.features.shortage_features import feature_columns_for_horizon

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"


def test_global_shap_summary_artifacts_and_additivity() -> None:
    if not (ARTIFACTS_DIR / "latest_shap_summary.json").exists():
        pytest.skip("SHAP summary artifacts not yet generated.")

    for h in (7, 14, 30):
        global_info = get_global_shap_importance(horizon_days=h)
        assert global_info["explainer_type"] == "shap.TreeExplainer"
        assert global_info["additivity_verification"]["passed"] is True
        assert global_info["additivity_verification"]["max_additivity_error"] < 1e-4

        returned_features = [f["feature"] for f in global_info["features"]]
        assert set(returned_features) == set(feature_columns_for_horizon(h))
        shares = sum(f["importance_share"] for f in global_info["features"])
        assert shares == pytest.approx(1.0, abs=0.01)


def test_live_individual_shap_explanations() -> None:
    if not (ARTIFACTS_DIR / "latest_shortage_model.json").exists():
        pytest.skip("Shortage classifier artifacts not yet trained.")
    if not check_database_health()["connected"]:
        pytest.skip("Live PostgreSQL not connected for SHAP explanation test.")

    session_factory = get_session_factory()
    with session_factory() as session:
        for h in (7, 14, 30):
            res = explain_medicine_shortage(session, "MED-001", horizon_days=h, top_k=5)
            assert res["medicine_id"] == "MED-001"
            assert res["horizon_days"] == h
            assert res["explainer_type"] == "shap.TreeExplainer"
            assert res["additivity_error"] < 1e-4
            assert len(res["all_contributions"]) == len(feature_columns_for_horizon(h))
            assert all(c["shap_value"] > 0 for c in res["positive_risk_drivers"])
            assert all(c["shap_value"] < 0 for c in res["negative_risk_mitigators"])
            assert res["is_synthetic"] is True

        # Verify explanations differ across distinct medicines (not hardcoded)
        exp_a = explain_medicine_shortage(session, "MED-001", horizon_days=7)
        exp_b = explain_medicine_shortage(session, "MED-011", horizon_days=7)
        assert (
            exp_a["predicted_log_odds"] != exp_b["predicted_log_odds"]
            or exp_a["all_contributions"][0]["feature_value"]
            != exp_b["all_contributions"][0]["feature_value"]
        )

        with pytest.raises(ValueError, match="Unsupported horizon_days"):
            explain_medicine_shortage(session, "MED-001", horizon_days=10)
        with pytest.raises(ValueError, match="Insufficient PostgreSQL data"):
            explain_medicine_shortage(session, "MED-NOPE", horizon_days=7)
