"""Classifier lifecycle: load, train-on-miss, classify."""

from __future__ import annotations

import logging
from pathlib import Path

from app.config import Settings
from app.ml.classifier import IntentClassifier, Mode, Prediction
from app.schemas.intent import ClassifyResponse

logger = logging.getLogger(__name__)


class ClassifierService:
    def __init__(self, classifier: IntentClassifier) -> None:
        self._classifier = classifier

    @property
    def is_loaded(self) -> bool:
        return self._classifier is not None

    @classmethod
    def bootstrap(cls, settings: Settings) -> ClassifierService:
        path = Path(settings.model_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if path.exists():
            logger.info("Loading intent model from %s", path)
            clf = IntentClassifier.load(str(path))
            return cls(clf)

        if not settings.auto_train_on_startup:
            raise FileNotFoundError(
                f"Model not found at {path} and INTENT_AUTO_TRAIN=false"
            )

        logger.warning(
            "Model missing at %s — training from synthetic data (dev only)",
            path,
        )
        clf = IntentClassifier(
            model=settings.classifier_backend,
            ambiguous_low=settings.ambiguous_low,
            ambiguous_high=settings.ambiguous_high,
        ).train()
        clf.save(str(path))
        logger.info("Saved new model to %s", path)
        return cls(clf)

    def classify(self, text: str, current_mode: Mode) -> ClassifyResponse:
        pred = self._classifier.predict(text)
        nudge = self._classifier.should_nudge(pred, current_mode=current_mode)
        return ClassifyResponse(
            label=pred.label,
            prob_agent=round(pred.prob_agent, 4),
            zone=pred.zone,
            nudge_to=nudge,
        )

    def predict_raw(self, text: str) -> Prediction:
        return self._classifier.predict(text)
