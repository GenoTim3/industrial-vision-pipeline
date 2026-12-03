"""Classifiers written with NumPy: a decision tree (CART, Gini) and k nearest neighbors.

Written from scratch so they work with any OpenCV version (OpenCV 5 dropped cv2.ml).
Features are standardized (zero mean, unit variance) before use.
A trained model is saved as one .npz file: the scaling values plus the training
samples. Loading rebuilds the classifier from them, which is instant for a
dataset this small.
"""
import json
from pathlib import Path

import numpy as np

from . import config


class Classifier:
    def __init__(self, kind: str = "tree", k: int = 5, max_depth: int = 6):
        if kind not in ("tree", "knn"):
            raise ValueError(f"unknown model '{kind}' (use 'tree' or 'knn')")
        self.kind, self.k, self.max_depth = kind, k, max_depth

    # ------------------------------------------------------------------ fit
    def fit(self, X, y) -> "Classifier":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-12] = 1.0             # constant feature: leave unscaled
        self.X_, self.y_ = X, np.asarray(y, dtype=np.int64)
        self._build()
        return self

    def _scaled(self, X) -> np.ndarray:
        return (np.atleast_2d(np.asarray(X, dtype=np.float64)) - self.mean_) / self.std_

    def _build(self) -> None:
        self.classes_ = np.unique(self.y_)
        Xs = self._scaled(self.X_)
        if self.kind == "knn":
            self._train = Xs
        else:
            self._root = self._grow(Xs, np.searchsorted(self.classes_, self.y_), depth=0)

    # ----------------------------------------------------------------- tree
    def _grow(self, X: np.ndarray, y: np.ndarray, depth: int):
        """Node = ("leaf", class_index) or ("split", feature, threshold, left, right)."""
        n, n_classes = len(y), len(self.classes_)
        counts = np.bincount(y, minlength=n_classes)
        majority = int(np.argmax(counts))
        if depth >= self.max_depth or n < 2 or counts.max() == n:
            return ("leaf", majority)

        parent_gini = 1.0 - ((counts / n) ** 2).sum()
        onehot = np.eye(n_classes)[y]
        best_score, best_feature, best_threshold = np.inf, None, None
        for j in range(X.shape[1]):
            order = np.argsort(X[:, j], kind="stable")
            xs, oh = X[order, j], onehot[order]
            left = np.cumsum(oh, axis=0)[:-1]           # class counts left of each cut
            right = oh.sum(axis=0) - left
            n_left = np.arange(1, n)
            n_right = n - n_left
            g_left = 1.0 - ((left / n_left[:, None]) ** 2).sum(axis=1)
            g_right = 1.0 - ((right / n_right[:, None]) ** 2).sum(axis=1)
            score = (n_left * g_left + n_right * g_right) / n
            score = np.where(xs[:-1] < xs[1:], score, np.inf)   # only cut between distinct values
            i = int(np.argmin(score))
            if score[i] < best_score:
                best_score, best_feature = score[i], j
                best_threshold = 0.5 * (xs[i] + xs[i + 1])

        if best_feature is None or best_score >= parent_gini - 1e-12:
            return ("leaf", majority)                   # no cut makes the node purer
        go_left = X[:, best_feature] <= best_threshold
        return ("split", best_feature, best_threshold,
                self._grow(X[go_left], y[go_left], depth + 1),
                self._grow(X[~go_left], y[~go_left], depth + 1))

    def _predict_tree(self, Xs: np.ndarray) -> np.ndarray:
        out = np.empty(len(Xs), dtype=int)
        for r, row in enumerate(Xs):
            node = self._root
            while node[0] == "split":
                node = node[3] if row[node[1]] <= node[2] else node[4]
            out[r] = self.classes_[node[1]]
        return out

    # ------------------------------------------------------------------ kNN
    def _predict_knn(self, Xs: np.ndarray) -> np.ndarray:
        dist = ((Xs[:, None, :] - self._train[None, :, :]) ** 2).sum(axis=2)
        k = min(self.k, len(self._train))
        nearest = np.argsort(dist, axis=1, kind="stable")[:, :k]
        out = np.empty(len(Xs), dtype=int)
        for r, idx in enumerate(nearest):
            labels = self.y_[idx]                       # ordered nearest first
            votes = {c: int((labels == c).sum()) for c in np.unique(labels)}
            top = max(votes.values())
            out[r] = next(c for c in labels if votes[c] == top)   # tie -> the nearest one wins
        return out

    # --------------------------------------------------------------- public
    def predict(self, X) -> np.ndarray:
        Xs = self._scaled(X)
        return self._predict_knn(Xs) if self.kind == "knn" else self._predict_tree(Xs)

    def score(self, X, y) -> float:
        """Accuracy = # correctly classified / # total classified."""
        return float((self.predict(X) == np.asarray(y)).mean())


def save_bundle(path, model: Classifier, class_names: dict, images: str, labels: str) -> None:
    meta = {"kind": model.kind, "k": model.k, "max_depth": model.max_depth,
            "class_names": {str(k): v for k, v in class_names.items()},
            "images": str(images), "labels": str(labels)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=model.mean_, std=model.std_, X=model.X_, y=model.y_,
             meta=json.dumps(meta))


def load_bundle(path=config.MODEL_PATH) -> dict:
    """Return {"model", "kind", "class_names", "images", "labels"}. Raises FileNotFoundError."""
    path = Path(path)
    if path.suffix != ".npz" and not path.exists():
        path = path.with_suffix(".npz")                 # np.savez appends .npz
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    model = Classifier(meta["kind"], meta["k"], meta["max_depth"])
    model.mean_, model.std_ = data["mean"], data["std"]
    model.X_, model.y_ = data["X"], data["y"]
    model._build()
    return {"model": model, "kind": meta["kind"],
            "class_names": {int(k): v for k, v in meta["class_names"].items()},
            "images": meta["images"], "labels": meta["labels"]}
