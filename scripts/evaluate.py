#!/usr/bin/env python3
"""Evaluate classifier accuracy and nudge scenarios on held-out data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.ml.classifier import IntentClassifier, Mode, Prediction
from app.ml.data.synthetic import NUDGE_SCENARIOS, TEST_DATA, TRAIN_DATA


def _label_name(y: int) -> Mode:
    return "agent" if y == 1 else "ask"


def evaluate_labels(clf: IntentClassifier, data: list[tuple[str, int]], name: str) -> float:
    correct = 0
    errors: list[tuple[str, int, Prediction]] = []

    for text, expected in data:
        pred = clf.predict(text)
        if (1 if pred.label == "agent" else 0) == expected:
            correct += 1
        else:
            errors.append((text, expected, pred))

    acc = correct / len(data) if data else 0.0
    print(f"\n=== {name} ({len(data)} examples) ===")
    print(f"Accuracy: {correct}/{len(data)} = {acc:.1%}")
    for text, expected, pred in errors:
        print(
            f"  [{_label_name(expected):>5} expected] "
            f"P(agent)={pred.prob_agent:.3f} zone={pred.zone} | {text}"
        )
    return acc


def evaluate_nudges(clf: IntentClassifier) -> float:
    correct = 0
    print(f"\n=== Nudge scenarios ({len(NUDGE_SCENARIOS)}) ===")
    for text, current_mode, expected in NUDGE_SCENARIOS:
        pred = clf.predict(text)
        nudge = clf.should_nudge(pred, current_mode=current_mode)  # type: ignore[arg-type]
        ok = nudge == expected
        correct += int(ok)
        mark = "ok" if ok else "FAIL"
        print(
            f"  [{mark}] mode={current_mode} nudge={nudge!r} "
            f"zone={pred.zone} P(agent)={pred.prob_agent:.3f} | {text}"
        )
    acc = correct / len(NUDGE_SCENARIOS)
    print(f"Nudge accuracy: {correct}/{len(NUDGE_SCENARIOS)} = {acc:.1%}")
    return acc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--retrain", action="store_true", help="Train fresh before eval")
    parser.add_argument("--min-accuracy", type=float, default=0.85)
    args = parser.parse_args()

    settings = get_settings()
    path = args.model_path or settings.model_path

    if args.retrain or not Path(path).exists():
        clf = IntentClassifier(
            model=settings.classifier_backend,
            ambiguous_low=settings.ambiguous_low,
            ambiguous_high=settings.ambiguous_high,
        ).train(TRAIN_DATA)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        clf.save(str(path))
        print(f"Trained -> {path}")
    else:
        clf = IntentClassifier.load(str(path))

    test_acc = evaluate_labels(clf, TEST_DATA, "Held-out test set")
    nudge_acc = evaluate_nudges(clf)

    if test_acc < args.min_accuracy or nudge_acc < args.min_accuracy:
        print("\nEvaluation below threshold.")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
