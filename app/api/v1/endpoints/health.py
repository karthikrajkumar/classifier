from __future__ import annotations

from fastapi import APIRouter, Request

from app import __version__
from app.schemas.intent import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    service = getattr(request.app.state, "classifier_service", None)
    loaded = service is not None and service.is_loaded
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        version=__version__,
    )
