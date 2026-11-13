"""Step 8: evaluate on the held-out 10% split.

    python -m vision_pipeline.evaluate
    python -m vision_pipeline.evaluate --cv 5     # extra: k-fold estimate
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score

from . import config
from .dataset import build_dataset, split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(config.MODEL_PATH))
    p.add_argument("--cv", type=int, default=0, help="also run k-fold cross-validation")
    args = p.parse_args()

    bundle = joblib.load(args.model)
    X, y, _ = build_dataset(Path(bundle["images"]), Path(bundle["labels"]))
    _, X_va, _, y_va = split(X, y)          # same seed -> same held-out samples
    pred = bundle["model"].predict(X_va)

    correct = int((pred == y_va).sum())
    print(f"validation accuracy = {correct}/{len(y_va)} = {correct / len(y_va):.3f}")
    print("\nconfusion matrix (rows = true, cols = predicted):")
    print(confusion_matrix(y_va, pred))
    print()
    print(classification_report(y_va, pred, zero_division=0))
    if len(y_va) < 30:
        print(f"note: only {len(y_va)} validation samples, so this estimate is noisy; "
              "use --cv 5 for a steadier number.")
    if args.cv:
        scores = cross_val_score(bundle["model"], X, y, cv=args.cv)
        print(f"{args.cv}-fold CV accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")


if __name__ == "__main__":
    main()