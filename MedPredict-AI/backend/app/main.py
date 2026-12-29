"""MedPredict AI FastAPI application entry point.

Phase 3 wires configuration and PostgreSQL health checks.
Full analytical endpoints will be added in Phase 8.
"""

from __future__ import annotations

from fastapi import FastAPI, Response, status

from backend.app.api.risk import router as risk_router
from backend.app.core.config import get_settings
from backend.app.database.session import check_database_health

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description=(
        "Intelligent Early Medicine Shortage Prediction and Risk Intelligence System. "
        "Uses synthetic academic simulation data."
    ),
    version="0.7.0",
)

app.include_router(risk_router)


@app.get("/api/health", tags=["Health"])
def health_check() -> dict[str, object]:
    """Application and database health check (never exposes credentials)."""
    db_health = check_database_health()
    return {
        "status": "ok" if db_health["connected"] else "degraded",
        "service": "medpredict-ai",
        "phase": "3",
        "database": db_health,
    }


@app.get("/api/health/db", tags=["Health"])
def database_health_check(response: Response) -> dict[str, object]:
    """Dedicated PostgreSQL connectivity health check returning 503 when disconnected."""
    db_health = check_database_health()
    if not db_health["connected"]:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return db_health
