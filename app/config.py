"""Application settings (environment variables + defaults)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="INTENT_",
        extra="ignore",
    )

    app_name: str = "Canvas Intent Classifier"
    app_version: str = "0.1.0"
    debug: bool = False

    model_path: Path = Path("artifacts/intent_model.joblib")
    auto_train_on_startup: bool = True
    classifier_backend: Literal["logreg", "svm"] = "logreg"

    ambiguous_low: float = 0.35
    ambiguous_high: float = 0.65

    api_v1_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    host: str = "0.0.0.0"
    port: int = 8000


@lru_cache
def get_settings() -> Settings:
    return Settings()
