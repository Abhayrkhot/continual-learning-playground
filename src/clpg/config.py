"""Runtime settings, read from CLPG_* environment variables."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CLPG_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://clpg:clpg@localhost:55432/clpg"
    data_dir: str = "data"

    # Worker
    worker_concurrency: int = Field(
        default=128, ge=1, description="In-flight backend requests per worker"
    )
    worker_lease_seconds: float = Field(default=30.0, gt=0)
    worker_poll_seconds: float = Field(default=0.5, gt=0)
    worker_write_batch: int = Field(default=64, ge=1)
    scoring_processes: int = Field(default=4, ge=1)
    scoring_timeout_seconds: float = Field(default=5.0, gt=0)

    # Inference backend defaults (OpenAI-compatible)
    backend_timeout_seconds: float = Field(default=120.0, gt=0)
    backend_max_retries: int = Field(default=4, ge=0)

    # Upload limits
    max_upload_bytes: int = Field(default=200 * 1024 * 1024, ge=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
