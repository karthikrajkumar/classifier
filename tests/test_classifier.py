from __future__ import annotations

from app.ml.classifier import IntentClassifier
from app.ml.data.synthetic import TRAIN_DATA


def test_train_and_predict():
    mini = [x for x in TRAIN_DATA if x[1] == 0][:10] + [x for x in TRAIN_DATA if x[1] == 1][:10]
    clf = IntentClassifier().train(mini)
    pred = clf.predict("implement the journey")
    assert pred.label in ("ask", "agent")
    assert 0.0 <= pred.prob_agent <= 1.0


def test_should_nudge_ask_to_agent():
    clf = IntentClassifier().train(TRAIN_DATA)
    pred = clf.predict("implement our journey now")
    assert clf.should_nudge(pred, current_mode="ask") == "agent"


def test_should_not_nudge_informational():
    clf = IntentClassifier().train(TRAIN_DATA)
    pred = clf.predict("what is a journey in canvas")
    assert clf.should_nudge(pred, current_mode="ask") is None
