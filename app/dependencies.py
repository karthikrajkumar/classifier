from __future__ import annotations

from fastapi import HTTPException, Request

from app.ml.service import ClassifierService


def get_classifier_service(request: Request) -> ClassifierService:
    service: ClassifierService | None = getattr(
        request.app.state, "classifier_service", None
    )
    if service is None or not service.is_loaded:
        raise HTTPException(status_code=503, detail="Intent model not loaded")
    return service
