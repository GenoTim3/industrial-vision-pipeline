"""Real-world measurements: object length/width and the gaps between objects.

The scale comes from a coin in the frame (config.COIN_DIAMETER_MM), from
config.MM_PER_PX, or from --mm-per-px.

    python3 -m vision_pipeline.measure data/raw/s01/img_001.jpg
    python3 -m vision_pipeline.measure img.jpg --mm-per-px 0.1966
"""
import argparse
import math
from itertools import combinations

import cv2
import numpy as np

from . import config
from .features import extract_features
from .io_utils import load_image
from .pipeline import find_objects, load_model
from .scale import find_coin


def object_size(contour: np.ndarray) -> tuple[float, float]:
    """(length_px, width_px) from the minimum-area rectangle."""
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    return max(w, h), min(w, h)


def closest_points(ca: np.ndarray, cb: np.ndarray, shape) -> tuple[float, tuple, tuple]:
    """Shortest edge-to-edge distance (px) between two filled contours + the two points."""
    mask_b = np.zeros(shape[:2], np.uint8)
    cv2.drawContours(mask_b, [cb], -1, 255, -1)
    dt = cv2.distanceTransform(cv2.bitwise_not(mask_b), cv2.DIST_L2, 5)
    pa = ca.reshape(-1, 2)
    d = dt[pa[:, 1], pa[:, 0]]
    i = int(np.argmin(d))
    p = pa[i]
    pb = cb.reshape(-1, 2)
    q = pb[int(np.argmin(np.hypot(pb[:, 0] - p[0], pb[:, 1] - p[1])))]
    return float(d[i]), (int(p[0]), int(p[1])), (int(q[0]), int(q[1]))


def measure_image(image: np.ndarray, bundle: dict | None = None,
                  mm_per_px: float | None = None) -> dict:
    coin = find_coin(image)
    source = "manual"
    if mm_per_px is None:
        mm_per_px = config.MM_PER_PX
    if mm_per_px is None:
        if coin is None:
            raise ValueError("No scale: put a coin in the frame, away from the edges and "
                             "the tools, or pass --mm-per-px")
        mm_per_px, source = coin.mm_per_px, "coin"
    comps = find_objects(image)[2]

    names = [None] * len(comps)
    if bundle is not None and comps:
        feats = np.vstack([extract_features(c.contour) for c in comps])
        classes = bundle.get("class_names", config.CLASS_NAMES)
        names = [classes.get(int(v), str(v)) for v in bundle["model"].predict(feats)]

    objects = []
    for i, (c, name) in enumerate(zip(comps, names)):
        length, width = object_size(c.contour)
        objects.append({"id": i, "name": name or f"#{i}", "contour": c.contour,
                        "centroid": c.centroid, "length_mm": length * mm_per_px,
                        "width_mm": width * mm_per_px, "area_mm2": c.area * mm_per_px ** 2})

    gaps = []
    for a, b in combinations(objects, 2):
        edge_px, p, q = closest_points(a["contour"], b["contour"], image.shape)
        centroid_px = math.hypot(a["centroid"][0] - b["centroid"][0],
                                 a["centroid"][1] - b["centroid"][1])
        gaps.append({"a": a["id"], "b": b["id"], "edge_mm": edge_px * mm_per_px,
                     "centroid_mm": centroid_px * mm_per_px, "p": p, "q": q})
    return {"mm_per_px": mm_per_px, "source": source, "coin": coin,
            "objects": objects, "gaps": gaps}


def nearest_gaps(result: dict) -> list[dict]:
    """Each object's closest neighbor (duplicates removed), to keep the drawing readable."""
    best: dict = {}
    for g in result["gaps"]:
        for k in (g["a"], g["b"]):
            if k not in best or g["edge_mm"] < best[k]["edge_mm"]:
                best[k] = g
    return list({(g["a"], g["b"]): g for g in best.values()}.values())


def annotate(image: np.ndarray, result: dict, all_gaps: bool = False) -> np.ndarray:
    out = image.copy()
    coin = result["coin"]
    if coin is not None:
        cv2.circle(out, (int(coin.cx), int(coin.cy)), int(coin.diameter_px / 2), (255, 160, 0), 2)
        cv2.putText(out, f"{config.COIN_DIAMETER_MM:.1f} mm", (int(coin.cx - 40), int(coin.cy - coin.diameter_px / 2 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 160, 0), 2, cv2.LINE_AA)
    for o in result["objects"]:
        cv2.drawContours(out, [o["contour"]], -1, (0, 200, 0), 2)
        pts = o["contour"].reshape(-1, 2)
        x, y = pts[int(np.argmin(pts[:, 1]))]                      # topmost point of the tool
        cv2.putText(out, f"{o['name']}  L={o['length_mm']:.1f} mm", (int(x) - 40, max(18, int(y) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    for g in (result["gaps"] if all_gaps else nearest_gaps(result)):
        cv2.line(out, g["p"], g["q"], (0, 140, 255), 2)
        mid = ((g["p"][0] + g["q"][0]) // 2 + 6, (g["p"][1] + g["q"][1]) // 2)
        cv2.putText(out, f"{g['edge_mm']:.1f} mm", mid, cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 140, 255), 2, cv2.LINE_AA)
    return out


def main():
    p = argparse.ArgumentParser(description="Measure object sizes and gaps in mm.")
    p.add_argument("image")
    p.add_argument("--model", default=str(config.MODEL_PATH))
    p.add_argument("--mm-per-px", type=float, default=None, help="skip the coin, use this scale")
    p.add_argument("--out", default=str(config.OUTPUTS_DIR / "measured.png"))
    p.add_argument("--all-gaps", action="store_true", help="draw every pairwise gap")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    image = load_image(args.image)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    try:
        bundle = load_model(args.model)
    except FileNotFoundError:
        bundle = None
    try:
        result = measure_image(image, bundle, args.mm_per_px)
    except ValueError as e:
        raise SystemExit(str(e))

    coin = result["coin"]
    src = f"coin, {coin.diameter_px:.0f} px wide" if result["source"] == "coin" else "manual"
    print(f"scale: {result['mm_per_px']:.4f} mm/px ({src})\n")
    for o in result["objects"]:
        print(f"object {o['id']} [{o['name']}]: length {o['length_mm']:.1f} mm, "
              f"width {o['width_mm']:.1f} mm, area {o['area_mm2']:.0f} mm^2")
    print()
    for g in result["gaps"]:
        print(f"object {g['a']} <-> {g['b']}: edge gap {g['edge_mm']:.1f} mm, "
              f"center distance {g['centroid_mm']:.1f} mm")
    annotated = annotate(image, result, args.all_gaps)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, annotated)
    print(f"\nsaved {args.out}")
    if args.show:
        cv2.imshow("measured", annotated)
        cv2.waitKey(0)


if __name__ == "__main__":
    main()