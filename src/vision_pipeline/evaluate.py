"""Step 8: evaluate on the held-out 10% split (NumPy metrics).

    python3 -m vision_pipeline.evaluate
    python3 -m vision_pipeline.evaluate --cv 5     # extra: k-fold estimate
"""
import argparse
from pathlib import Path

import numpy as np

from . import config
from .classifier import Classifier, load_bundle
from .dataset import build_dataset, kfold_indices, split


def confusion_matrix(y_true, y_pred, classes) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    index = {c: i for i, c in enumerate(classes)}
    m = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[index[t], index[p]] += 1
    return m


def print_report(cm: np.ndarray, names: list[str]) -> None:
    width = max(8, max(len(n) for n in names) + 2)
    print("confusion matrix (rows = true, columns = predicted):")
    print(" " * width + "".join(f"{n:>{width}}" for n in names))
    for name, row in zip(names, cm):
        print(f"{name:<{width}}" + "".join(f"{v:>{width}d}" for v in row))
    print(f"\n{'':<{width}}{'precision':>{width}}{'recall':>{width}}{'support':>{width}}")
    for i, name in enumerate(names):
        tp, col, row = cm[i, i], cm[:, i].sum(), cm[i].sum()
        precision = tp / col if col else 0.0
        recall = tp / row if row else 0.0
        print(f"{name:<{width}}{precision:>{width}.2f}{recall:>{width}.2f}{row:>{width}d}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(config.MODEL_PATH))
    p.add_argument("--cv", type=int, default=0, help="also run k-fold cross-validation")
    args = p.parse_args()

    bundle = load_bundle(args.model)
    X, y, _ = build_dataset(Path(bundle["images"]), Path(bundle["labels"]))
    _, X_va, _, y_va = split(X, y)          # same seed -> same held-out samples
    pred = bundle["model"].predict(X_va)

    correct = int((pred == y_va).sum())
    print(f"validation accuracy = {correct}/{len(y_va)} = {correct / len(y_va):.3f}\n")
    classes = sorted(set(y.tolist()))
    names = [bundle["class_names"].get(c, str(c)) for c in classes]
    print_report(confusion_matrix(y_va, pred, classes), names)

    if len(y_va) < 30:
        print(f"\nnote: only {len(y_va)} validation samples, so this estimate is noisy; "
              "use --cv 5 for a steadier number.")
    if args.cv:
        scores = []
        for tr, va in kfold_indices(y, args.cv):
            fold_model = Classifier(bundle["kind"]).fit(X[tr], y[tr])
            scores.append(fold_model.score(X[va], y[va]))
        print(f"{args.cv}-fold CV accuracy: {np.mean(scores):.3f} +/- {np.std(scores):.3f}")


if __name__ == "__main__":
    main()
