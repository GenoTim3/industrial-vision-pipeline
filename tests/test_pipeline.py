import numpy as np

from vision_pipeline import synthetic
from vision_pipeline.classifier import Classifier, load_bundle, save_bundle
from vision_pipeline.dataset import build_dataset, kfold_indices, split
from vision_pipeline.features import FEATURE_NAMES, extract_features
from vision_pipeline.pipeline import find_objects, run_pipeline


def test_every_synthetic_object_is_found(tmp_path):
    rng = np.random.default_rng(1)
    for _ in range(5):
        img, truth = synthetic.make_image(rng)
        comps = find_objects(img)[2]
        assert len(comps) == len(truth)


def test_feature_vector_shape():
    img, _ = synthetic.make_image(np.random.default_rng(2))
    comps = find_objects(img)[2]
    assert extract_features(comps[0].contour).shape == (len(FEATURE_NAMES),)


def test_split_is_stratified_and_90_10():
    y = np.repeat([0, 1, 2], [40, 40, 30])
    X = np.arange(len(y), dtype=float).reshape(-1, 1)
    X_tr, X_va, y_tr, y_va = split(X, y)
    assert len(y_tr) + len(y_va) == len(y) and set(X_tr.ravel()).isdisjoint(X_va.ravel())
    assert abs(len(y_va) / len(y) - 0.1) < 0.03
    assert set(np.unique(y_va)) == {0, 1, 2}


def test_kfold_covers_every_sample_once():
    y = np.repeat([0, 1, 2], 20)
    seen = np.concatenate([va for _, va in kfold_indices(y, 5)])
    assert sorted(seen) == list(range(len(y)))


def test_end_to_end_accuracy(tmp_path):
    synthetic.generate(tmp_path, n=25, seed=0)
    X, y, _ = build_dataset(tmp_path, tmp_path / "labels.csv")
    X_tr, X_va, y_tr, y_va = split(X, y)
    for kind in ("tree", "knn"):
        model = Classifier(kind).fit(X_tr, y_tr)
        assert model.score(X_va, y_va) > 0.9
    img, truth = synthetic.make_image(np.random.default_rng(3))
    dets = run_pipeline(img, {"model": model, "class_names": synthetic.SHAPE_NAMES})
    assert len(dets) == len(truth) and all(d.label is not None for d in dets)


def test_saved_model_predicts_the_same(tmp_path):
    synthetic.generate(tmp_path, n=10, seed=1)
    X, y, _ = build_dataset(tmp_path, tmp_path / "labels.csv")
    for kind in ("tree", "knn"):
        model = Classifier(kind).fit(X, y)
        save_bundle(tmp_path / "m.npz", model, synthetic.SHAPE_NAMES, "imgs", "labels.csv")
        again = load_bundle(tmp_path / "m.npz")
        assert (again["model"].predict(X) == model.predict(X)).all()
        assert again["class_names"][0] == "circle"
