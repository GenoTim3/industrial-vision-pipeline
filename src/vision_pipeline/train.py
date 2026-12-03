"""Step 7: train a classifier on the 90% training split (OpenCV ml + NumPy).

    python3 -m vision_pipeline.train --model tree
    python3 -m vision_pipeline.train --model knn
"""
import argparse
from pathlib import Path

from . import config
from .classifier import Classifier, save_bundle
from .dataset import build_dataset, split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["tree", "knn"], default="tree")
    p.add_argument("--images", default=str(config.DATA_RAW))
    p.add_argument("--labels", default=str(config.LABELS_CSV))
    p.add_argument("--out", default=str(config.MODEL_PATH))
    args = p.parse_args()

    X, y, _ = build_dataset(Path(args.images), Path(args.labels))
    X_tr, X_va, y_tr, y_va = split(X, y)
    model = Classifier(args.model).fit(X_tr, y_tr)

    save_bundle(args.out, model, config.CLASS_NAMES, args.images, args.labels)
    print(f"samples: {len(y)} (train {len(y_tr)}, validation {len(y_va)})")
    print(f"training accuracy: {model.score(X_tr, y_tr):.3f}")
    print(f"saved model -> {args.out}   (run evaluate for validation accuracy)")


if __name__ == "__main__":
    main()
