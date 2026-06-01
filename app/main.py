"""
FastAPI application entrypoint.

Run:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.v1.router import api_router
from app.config import Settings, get_settings
from app.core.lifespan import lifespan
from app.dependencies import get_classifier_service
from app.ml.service import ClassifierService
from app.schemas.intent import ClassifyRequest, ClassifyResponse, HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version or __version__,
        description=(
            "Non-LLM intent classifier for reinvention.ai Canvas: classifies user "
            "messages as ask (information) vs agent (execution) and returns mode "
            "nudge hints when a journey moves from planning to implementation."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    application.state.settings = settings

    if settings.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    application.include_router(api_router, prefix=settings.api_v1_prefix)

    @application.post(
        "/classify-intent",
        response_model=ClassifyResponse,
        tags=["intent"],
        summary="Classify intent (legacy path)",
    )
    def classify_intent_legacy(
        body: ClassifyRequest,
        service: ClassifierService = Depends(get_classifier_service),
    ) -> ClassifyResponse:
        """Backward-compatible alias for POST /api/v1/classify-intent."""
        return service.classify(body.text, body.current_mode)

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def root_health(request: Request) -> HealthResponse:
        from app.api.v1.endpoints.health import health

        return health(request)

    return application


app = create_app()
