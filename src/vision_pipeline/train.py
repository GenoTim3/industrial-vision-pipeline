"""Step 7: train a classifier on the 90% training split.

    python -m vision_pipeline.train --model tree
    python -m vision_pipeline.train --model knn
"""
import argparse
from pathlib import Path

import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config
from .dataset import build_dataset, split
from .features import FEATURE_NAMES


def make_model(kind: str):
    if kind == "tree":
        clf = DecisionTreeClassifier(max_depth=6, random_state=config.RANDOM_SEED)
    elif kind == "knn":
        clf = KNeighborsClassifier(n_neighbors=5)
    else:
        raise ValueError(f"unknown model '{kind}'")
    return make_pipeline(StandardScaler(), clf)   # scaling matters for kNN


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["tree", "knn"], default="tree")
    p.add_argument("--images", default=str(config.DATA_RAW))
    p.add_argument("--labels", default=str(config.LABELS_CSV))
    p.add_argument("--out", default=str(config.MODEL_PATH))
    args = p.parse_args()

    X, y, _ = build_dataset(Path(args.images), Path(args.labels))
    X_tr, X_va, y_tr, y_va = split(X, y)
    model = make_model(args.model).fit(X_tr, y_tr)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "kind": args.model,
                 "feature_names": FEATURE_NAMES,
                 "class_names": config.CLASS_NAMES,
                 "images": args.images, "labels": args.labels}, args.out)
    print(f"samples: {len(y)} (train {len(y_tr)}, validation {len(y_va)})")
    print(f"training accuracy: {model.score(X_tr, y_tr):.3f}")
    print(f"saved model -> {args.out}   (run evaluate for validation accuracy)")


if __name__ == "__main__":
    main()