"""FastAPI endpoints for Phase 7 Risk Intelligence, Recommendations, Stockout Estimates, and Scenarios."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.database.session import get_db
from backend.app.schemas.risk import (
    RecommendationListResponse,
    RecommendationResponse,
    RiskAssessmentResponse,
    RiskListResponse,
    ScenarioRequest,
    ScenarioResponse,
    StockoutEstimateResponse,
)
from backend.app.services.recommendation_engine import (
    generate_all_recommendations,
    generate_recommendation_for_medicine,
)
from backend.app.services.risk_engine import (
    assess_all_medicines_risk,
    assess_medicine_risk,
)
from backend.app.services.scenario_engine import run_what_if_scenario
from backend.app.services.stockout_estimator import estimate_stockout_for_medicine

router = APIRouter(prefix="/api", tags=["Risk Intelligence & Recommendations"])


def _handle_service_error(exc: Exception) -> HTTPException:
    if isinstance(exc, FileNotFoundError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Required ML artifacts unavailable: {exc}",
        )
    if isinstance(exc, ValueError):
        msg = str(exc)
        code = (
            status.HTTP_404_NOT_FOUND
            if ("Insufficient PostgreSQL data" in msg or "No demand history" in msg)
            else status.HTTP_422_UNPROCESSABLE_ENTITY
        )
        return HTTPException(status_code=code, detail=msg)
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Risk intelligence service error: {type(exc).__name__}",
    )


@router.get("/risk", response_model=RiskListResponse)
def list_medicine_risks(
    as_of_date: date | None = Query(default=None),
    include_shap: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> dict:
    """Return unified risk assessments across all medicines."""
    try:
        return assess_all_medicines_risk(db, as_of_date=as_of_date, include_shap=include_shap)
    except Exception as exc:
        raise _handle_service_error(exc) from exc


@router.get("/risk/{medicine_id}", response_model=RiskAssessmentResponse)
def get_medicine_risk(
    medicine_id: str,
    as_of_date: date | None = Query(default=None),
    include_shap: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict:
    """Return unified risk intelligence and SHAP explanation for one medicine."""
    try:
        return assess_medicine_risk(db, medicine_id, as_of_date=as_of_date, include_shap=include_shap)
    except Exception as exc:
        raise _handle_service_error(exc) from exc


@router.get("/recommendations", response_model=RecommendationListResponse)
def list_recommendations(
    as_of_date: date | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    """Return preventive procurement recommendations for all medicines."""
    try:
        return generate_all_recommendations(db, as_of_date=as_of_date)
    except Exception as exc:
        raise _handle_service_error(exc) from exc


@router.get("/recommendations/{medicine_id}", response_model=RecommendationResponse)
def get_medicine_recommendation(
    medicine_id: str,
    as_of_date: date | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    """Return preventive procurement recommendation for one medicine."""
    try:
        return generate_recommendation_for_medicine(db, medicine_id, as_of_date=as_of_date)
    except Exception as exc:
        raise _handle_service_error(exc) from exc


@router.get("/stockout-estimates/{medicine_id}", response_model=StockoutEstimateResponse)
def get_stockout_estimate(
    medicine_id: str,
    horizon_days: int = Query(default=30),
    as_of_date: date | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    """Return day-by-day projected inventory and estimated stockout date."""
    try:
        return estimate_stockout_for_medicine(
            db, medicine_id, horizon_days=horizon_days, as_of_date=as_of_date
        )
    except Exception as exc:
        raise _handle_service_error(exc) from exc


@router.post("/scenarios", response_model=ScenarioResponse)
def simulate_scenario(
    payload: ScenarioRequest,
    as_of_date: date | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    """Run an in-memory what-if simulation without modifying PostgreSQL records."""
    try:
        return run_what_if_scenario(db, payload, as_of_date=as_of_date)
    except Exception as exc:
        raise _handle_service_error(exc) from exc
