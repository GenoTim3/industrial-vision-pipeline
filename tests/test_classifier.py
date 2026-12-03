import numpy as np

from vision_pipeline.classifier import Classifier


def blobs(seed=0, per_class=30):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(m, 0.6, (per_class, 4)) for m in (0.0, 3.0, 6.0)])
    y = np.repeat([0, 1, 2], per_class)
    return X, y


def test_tree_and_knn_learn_separable_classes():
    X, y = blobs(0)
    X_new, y_new = blobs(1)
    for kind in ("tree", "knn"):
        model = Classifier(kind).fit(X, y)
        assert model.score(X, y) > 0.97
        assert model.score(X_new, y_new) > 0.95


def test_tree_learns_a_non_linear_rule():
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, (400, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)          # XOR quadrants
    model = Classifier("tree", max_depth=4).fit(X[:300], y[:300])
    assert model.score(X[300:], y[300:]) > 0.9


def test_works_without_cv2_ml(monkeypatch):
    import cv2
    monkeypatch.delattr(cv2, "ml", raising=False)             # simulate OpenCV 5 pip build
    X, y = blobs(3)
    assert Classifier("tree").fit(X, y).score(X, y) > 0.95
    assert Classifier("knn").fit(X, y).score(X, y) > 0.95


def test_constant_feature_and_single_sample_class():
    X = np.column_stack([np.ones(10), np.arange(10.0)])
    y = np.array([0] * 5 + [1] * 5)
    assert Classifier("tree").fit(X, y).score(X, y) == 1.0
    assert Classifier("knn", k=3).fit(X, y).score(X, y) == 1.0
