"""Step 9: full production pipeline.

    image -> enhance -> segment -> components -> features -> classify

CLI:
    python -m vision_pipeline.pipeline path/to/image.png --out outputs/result.png
"""
import argparse
from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from .classifier import load_bundle
from .components import Component, extract_components
from .enhancement import enhance
from .features import extract_features
from .io_utils import load_image
from .scale import find_coin
from .segmentation import segment


@dataclass
class Detection:
    component: Component
    features: np.ndarray
    label: int | None
    class_name: str | None


def find_objects(image: np.ndarray):
    """Steps 2-4. Returns (enhanced, label_image, components).

    A scale coin in the frame is not an object, so it is removed here.
    """
    enhanced = enhance(image)
    labels = segment(enhanced)
    comps = extract_components(labels)
    if config.EXCLUDE_COIN:
        coin = find_coin(image, labels > 0)
        if coin is not None:
            comps = [c for c in comps if not coin.contains(c.centroid)]
    return enhanced, labels, comps


def load_model(path=config.MODEL_PATH) -> dict:
    return load_bundle(path)


def run_pipeline(image: np.ndarray, bundle: dict | None = None) -> list[Detection]:
    """Process one BGR (or gray) image. Without a model, labels are None."""
    _, _, comps = find_objects(image)
    feats = [extract_features(c.contour) for c in comps]
    labels = [None] * len(comps)
    if bundle is not None and comps:
        labels = [int(v) for v in bundle["model"].predict(np.vstack(feats))]
    names = bundle.get("class_names", config.CLASS_NAMES) if bundle else {}
    return [Detection(c, f, l, None if l is None else names.get(l, str(l)))
            for c, f, l in zip(comps, feats, labels)]


def annotate(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for d in detections:
        x, y, w, h = d.component.bbox
        cv2.drawContours(out, [d.component.contour], -1, (0, 200, 0), 2)
        text = d.class_name if d.class_name is not None else f"#{d.component.segment_id}"
        cv2.putText(out, text, (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return out


def main():
    p = argparse.ArgumentParser(description="Run the full pipeline on one image.")
    p.add_argument("image")
    p.add_argument("--model", default=str(config.MODEL_PATH))
    p.add_argument("--out", default=str(config.OUTPUTS_DIR / "result.png"))
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    image = load_image(args.image)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    try:
        bundle = load_model(args.model)
    except FileNotFoundError:
        print("No trained model found; detecting objects only.")
        bundle = None

    detections = run_pipeline(image, bundle)
    for i, d in enumerate(detections):
        print(f"object {i}: centroid=({d.component.centroid[0]:.0f},"
              f"{d.component.centroid[1]:.0f}) area={d.component.area:.0f} "
              f"class={d.class_name}")
    result = annotate(image, detections)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, result)
    print(f"{len(detections)} objects -> {args.out}")
    if args.show:
        cv2.imshow("result", result)
        cv2.waitKey(0)


if __name__ == "__main__":
    main()
