"""SQLAlchemy 2.x PostgreSQL engine, session factory, and safe health check."""

from __future__ import annotations

import time
from collections.abc import Generator
from typing import Any

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def _sanitize_error(exc: Exception) -> str:
    """Return a concise error message without leaking connection strings or passwords."""
    msg = str(exc)
    settings = get_settings()
    if settings.database_url:
        try:
            pwd = make_url(settings.database_url).password
            if pwd:
                msg = msg.replace(pwd, "***")
        except Exception:
            pass
    return msg.splitlines()[0][:300]


def get_engine() -> Engine:
    """Lazily construct and cache the SQLAlchemy PostgreSQL engine."""
    global _engine, _session_factory
    if _engine is None:
        settings = get_settings()
        url = settings.validate_database_url()
        _engine = create_engine(
            url,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=10,
            echo=False,
        )
        _session_factory = sessionmaker(
            bind=_engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the bound sessionmaker, initializing the engine if needed."""
    global _session_factory
    if _session_factory is None:
        get_engine()
    assert _session_factory is not None
    return _session_factory


def reset_engine() -> None:
    """Dispose and clear cached engine/session factory (useful in tests)."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency providing a scoped SQLAlchemy database session."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.close()


def check_database_health() -> dict[str, Any]:
    """Execute a lightweight SELECT 1 health check against PostgreSQL."""
    settings = get_settings()
    masked_url = settings.masked_database_url()
    if not settings.database_url:
        return {
            "connected": False,
            "configured": False,
            "target": masked_url,
            "driver": "psycopg",
            "latency_ms": None,
            "error": (
                "DATABASE_URL is not configured. Copy backend/.env.example to "
                "backend/.env and enter your PostgreSQL credentials locally."
            ),
        }

    start = time.perf_counter()
    try:
        engine = get_engine()
        with engine.connect() as conn:
            result = conn.execute(text("SELECT version(), current_database()")).one()
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "connected": True,
            "configured": True,
            "target": masked_url,
            "database": str(result[1]),
            "server_version": str(result[0]).split(",")[0],
            "driver": "psycopg",
            "latency_ms": elapsed_ms,
            "error": None,
        }
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "connected": False,
            "configured": True,
            "target": masked_url,
            "driver": "psycopg",
            "latency_ms": elapsed_ms,
            "error": _sanitize_error(exc),
        }
