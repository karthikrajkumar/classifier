from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    return tmp_path / "test_model.joblib"


@pytest.fixture
def settings(model_path: Path) -> Settings:
    return Settings(
        model_path=model_path,
        auto_train_on_startup=True,
        cors_origins=[],
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    app = create_app(settings)
    with TestClient(app) as c:
        yield c
