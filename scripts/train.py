#!/usr/bin/env python3
"""Train the intent model and write artifact to disk."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python scripts/train.py` from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.ml.classifier import IntentClassifier
from app.ml.data.synthetic import TRAIN_DATA


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Canvas intent classifier")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Model output path (default: INTENT_MODEL_PATH / artifacts/)",
    )
    parser.add_argument(
        "--model",
        choices=["logreg", "svm"],
        default=None,
        help="Classifier backend (default: from settings)",
    )
    args = parser.parse_args()

    settings = get_settings()
    out = args.output or settings.model_path
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    backend = args.model or settings.classifier_backend
    clf = IntentClassifier(
        model=backend,
        ambiguous_low=settings.ambiguous_low,
        ambiguous_high=settings.ambiguous_high,
    ).train(TRAIN_DATA)
    clf.save(str(out))

    print(f"Trained on {len(TRAIN_DATA)} examples -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
