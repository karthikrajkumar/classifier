"""
Non-LLM ask-vs-agent intent classifier for reinvention.ai Canvas BFF.

Pipeline: TF-IDF (word + char n-grams) -> linear classifier with calibrated
probabilities for three-zone nudge logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

Zone = Literal["confident_ask", "ambiguous", "confident_agent"]
Mode = Literal["ask", "agent"]


@dataclass
class Prediction:
    label: Mode
    prob_agent: float
    zone: Zone


class IntentClassifier:
    """TF-IDF + linear classifier for ask-vs-agent intent."""

    def __init__(
        self,
        model: Literal["logreg", "svm"] = "logreg",
        ambiguous_low: float = 0.35,
        ambiguous_high: float = 0.65,
    ):
        self.model = model
        self.ambiguous_low = ambiguous_low
        self.ambiguous_high = ambiguous_high

    def train(self, data: list[tuple[str, int]] | None = None) -> IntentClassifier:
        if data is None:
            from app.ml.data.synthetic import TRAIN_DATA

            data = TRAIN_DATA

        texts = [t for t, _ in data]
        labels = np.array([y for _, y in data])

        word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            sublinear_tf=True,
        )

        if self.model == "logreg":
            clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=1000)
        else:
            base = LinearSVC(C=1.0, class_weight="balanced")
            clf = CalibratedClassifierCV(base, cv=3)

        self._word_vec = word_vec
        self._char_vec = char_vec
        Xw = word_vec.fit_transform(texts)
        Xc = char_vec.fit_transform(texts)
        X = hstack([Xw, Xc]).tocsr()

        clf.fit(X, labels)
        self._clf = clf
        return self

    def _vectorize(self, text: str):
        Xw = self._word_vec.transform([text])
        Xc = self._char_vec.transform([text])
        return hstack([Xw, Xc]).tocsr()

    def predict(self, text: str) -> Prediction:
        X = self._vectorize(text)
        prob_agent = float(self._clf.predict_proba(X)[0, 1])

        if prob_agent <= self.ambiguous_low:
            zone: Zone = "confident_ask"
        elif prob_agent >= self.ambiguous_high:
            zone = "confident_agent"
        else:
            zone = "ambiguous"

        label: Mode = "agent" if prob_agent >= 0.5 else "ask"
        return Prediction(label=label, prob_agent=prob_agent, zone=zone)

    def should_nudge(self, pred: Prediction, current_mode: Mode) -> Optional[Mode]:
        if current_mode == "ask" and pred.zone == "confident_agent":
            return "agent"
        if current_mode == "agent" and pred.zone == "confident_ask":
            return "ask"
        return None

    def save(self, path: str) -> None:
        joblib.dump(
            {
                "model": self.model,
                "ambiguous_low": self.ambiguous_low,
                "ambiguous_high": self.ambiguous_high,
                "word_vec": self._word_vec,
                "char_vec": self._char_vec,
                "clf": self._clf,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> IntentClassifier:
        blob = joblib.load(path)
        obj = cls(
            model=blob["model"],
            ambiguous_low=blob["ambiguous_low"],
            ambiguous_high=blob["ambiguous_high"],
        )
        obj._word_vec = blob["word_vec"]
        obj._char_vec = blob["char_vec"]
        obj._clf = blob["clf"]
        return obj
