from __future__ import annotations

from fastapi import APIRouter, Depends

from app.dependencies import get_classifier_service
from app.ml.service import ClassifierService
from app.schemas.intent import ClassifyRequest, ClassifyResponse

router = APIRouter(tags=["intent"])


@router.post("/classify-intent", response_model=ClassifyResponse)
def classify_intent(
    body: ClassifyRequest,
    service: ClassifierService = Depends(get_classifier_service),
) -> ClassifyResponse:
    return service.classify(body.text, body.current_mode)
