"""Build (X, y) from images + labels.csv.

labels.csv columns: image,cx,cy,label
A label row is matched to the component whose centroid is nearest (within
LABEL_MATCH_TOL_PX), so labels survive changes to enhancement/segmentation.
"""
import csv
from pathlib import Path

import numpy as np

from . import config
from .features import extract_features
from .io_utils import load_image
from .pipeline import find_objects

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def read_labels(csv_path: Path) -> dict[str, list[tuple[float, float, int]]]:
    rows: dict[str, list] = {}
    path = Path(csv_path)
    if not path.exists():
        return rows
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["image"], []).append(
                (float(r["cx"]), float(r["cy"]), int(r["label"])))
    return rows


def write_labels(csv_path: Path, rows: dict[str, list]) -> None:
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "cx", "cy", "label"])
        for image in sorted(rows):
            for cx, cy, label in rows[image]:
                w.writerow([image, f"{cx:.1f}", f"{cy:.1f}", label])


def build_dataset(images_root: Path, labels_csv: Path):
    """Return X (n,d), y (n,), meta list of (image, cx, cy)."""
    labels = read_labels(labels_csv)
    X, y, meta, unmatched = [], [], [], 0
    for image_name, rows in labels.items():
        img = load_image(Path(images_root) / image_name)
        if img is None:
            print(f"warning: cannot read {image_name}")
            continue
        comps = find_objects(img)[2]
        used = set()
        for cx, cy, label in rows:
            if not comps:
                unmatched += 1
                continue
            d = [np.hypot(c.centroid[0] - cx, c.centroid[1] - cy) for c in comps]
            j = int(np.argmin(d))
            if d[j] > config.LABEL_MATCH_TOL_PX or j in used:
                unmatched += 1
                continue
            used.add(j)
            X.append(extract_features(comps[j].contour))
            y.append(label)
            meta.append((image_name, cx, cy))
    if unmatched:
        print(f"warning: {unmatched} label(s) did not match a detected component")
    if not X:
        raise SystemExit("No labeled samples found. Run labeling first.")
    return np.vstack(X), np.array(y), meta


def split_indices(y, train_fraction=config.TRAIN_FRACTION, seed=config.RANDOM_SEED):
    """Deterministic stratified split: every class is split by the same fraction."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    train, val = [], []
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        n_val = int(round((1.0 - train_fraction) * len(idx)))
        if len(idx) >= 2:
            n_val = min(max(n_val, 1), len(idx) - 1)   # every class appears in both sets
        else:
            n_val = 0
        val.extend(idx[:n_val])
        train.extend(idx[n_val:])
    return np.array(sorted(train)), np.array(sorted(val))


def split(X, y, train_fraction=config.TRAIN_FRACTION, seed=config.RANDOM_SEED):
    """Returns X_train, X_val, y_train, y_val (default 90/10, stratified)."""
    y = np.asarray(y)
    tr, va = split_indices(y, train_fraction, seed)
    return X[tr], X[va], y[tr], y[va]


def kfold_indices(y, k: int, seed=config.RANDOM_SEED):
    """Yield (train_idx, val_idx) for stratified k-fold cross-validation."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    fold_of = np.zeros(len(y), dtype=int)
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        fold_of[idx] = np.arange(len(idx)) % k
    for f in range(k):
        yield np.flatnonzero(fold_of != f), np.flatnonzero(fold_of == f)
