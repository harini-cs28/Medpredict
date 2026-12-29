"""Application settings loaded securely from environment variables / local .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
ENV_FILE = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    """Central configuration; credentials must come from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "MedPredict AI"
    app_env: str = "development"
    debug: bool = False
    api_prefix: str = "/api"

    # Intentionally empty by default: never hardcode passwords in source code.
    database_url: str = Field(
        default="",
        description="SQLAlchemy PostgreSQL URL using Psycopg 3 (postgresql+psycopg://...).",
    )

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    ml_artifacts_dir: str = "ml/artifacts"
    synthetic_data_dir: str = "ml/data/generated"

    # Configurable shortage risk thresholds (display defaults)
    risk_threshold_medium: float = 0.30
    risk_threshold_high: float = 0.60
    risk_threshold_critical: float = 0.80
    safety_buffer_days: int = 3

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def resolved_ml_artifacts_dir(self) -> Path:
        p = Path(self.ml_artifacts_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def resolved_synthetic_data_dir(self) -> Path:
        p = Path(self.synthetic_data_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def masked_database_url(self) -> str:
        """Return database URL with password masked for safe logging/diagnostics."""
        if not self.database_url:
            return "<not configured>"
        try:
            url = make_url(self.database_url)
            return url.render_as_string(hide_password=True)
        except Exception:
            return "<invalid database url>"

    def validate_database_url(self) -> str:
        """Return configured database_url or raise a clear configuration error."""
        if not self.database_url:
            raise RuntimeError(
                "DATABASE_URL is not configured. Copy backend/.env.example to backend/.env "
                "and set your PostgreSQL credentials locally."
            )
        if not self.database_url.startswith("postgresql+psycopg://"):
            raise RuntimeError(
                "DATABASE_URL must use the Psycopg 3 driver prefix 'postgresql+psycopg://'."
            )
        return self.database_url


@lru_cache
def get_settings() -> Settings:
    """Cached application settings instance."""
    return Settings()
