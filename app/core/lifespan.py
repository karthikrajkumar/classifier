from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import Settings
from app.ml.service import ClassifierService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    try:
        app.state.classifier_service = ClassifierService.bootstrap(settings)
    except Exception:
        logger.exception("Failed to load intent classifier")
        app.state.classifier_service = None
    yield
    app.state.classifier_service = None
