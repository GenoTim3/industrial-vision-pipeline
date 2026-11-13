import numpy as np

from vision_pipeline import synthetic
from vision_pipeline.dataset import build_dataset, split
from vision_pipeline.features import FEATURE_NAMES, extract_features
from vision_pipeline.pipeline import find_objects, run_pipeline
from vision_pipeline.train import make_model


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


def test_end_to_end_accuracy(tmp_path):
    synthetic.generate(tmp_path, n=25, seed=0)
    X, y, _ = build_dataset(tmp_path, tmp_path / "labels.csv")
    X_tr, X_va, y_tr, y_va = split(X, y)
    model = make_model("tree").fit(X_tr, y_tr)
    assert model.score(X_va, y_va) > 0.9
    img, truth = synthetic.make_image(np.random.default_rng(3))
    dets = run_pipeline(img, {"model": model, "class_names": synthetic.SHAPE_NAMES})
    assert len(dets) == len(truth) and all(d.label is not None for d in dets)