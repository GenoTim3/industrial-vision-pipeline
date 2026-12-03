"""Generate fake labeled images (circles, squares, triangles) to test the pipeline
before real photos exist.

    python3 -m vision_pipeline.synthetic --n 25
    python3 -m vision_pipeline.train --images data/synthetic --labels data/synthetic/labels.csv
"""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from . import config
from .dataset import write_labels

SHAPE_NAMES = {0: "circle", 1: "square", 2: "triangle"}
W, H = 1280, 720
MARGIN = 90


def _draw_shape(img, kind, cx, cy, size, angle, color):
    if kind == 0:
        cv2.circle(img, (int(cx), int(cy)), int(size), color, -1, cv2.LINE_AA)
        return
    n = 4 if kind == 1 else 3
    start = math.pi / 4 if kind == 1 else -math.pi / 2
    pts = np.array([[cx + size * math.cos(start + angle + 2 * math.pi * k / n),
                     cy + size * math.sin(start + angle + 2 * math.pi * k / n)]
                    for k in range(n)], dtype=np.float32)
    cv2.fillPoly(img, [np.round(pts).astype(np.int32)], color, cv2.LINE_AA)


def make_image(rng: np.random.Generator):
    """Return (BGR image, [(cx, cy, label), ...])."""
    yy, xx = np.mgrid[0:H, 0:W]
    vignette = 1 - 0.12 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 4
    img = np.dstack([205 * vignette] * 3)
    placed, truth = [], []
    for _ in range(int(rng.integers(4, 10))):
        kind = int(rng.integers(0, 3))
        size = float(rng.uniform(42, 58))
        for _ in range(50):
            cx = rng.uniform(MARGIN, W - MARGIN)
            cy = rng.uniform(MARGIN, H - MARGIN)
            if all(math.hypot(cx - px, cy - py) > size + ps + 40 for px, py, ps in placed):
                break
        else:
            continue
        placed.append((cx, cy, size))
        base = np.full(3, rng.uniform(40, 70))
        _draw_shape(img, kind, cx, cy, size, rng.uniform(0, 2 * math.pi), tuple(float(v) for v in base))
        truth.append((cx, cy, kind))
    img = img + rng.normal(0, 4, img.shape)                      # sensor noise
    sp = rng.random(img.shape[:2])
    img[sp < 0.0005] = 0
    img[sp > 0.9995] = 255                                       # salt & pepper
    return np.clip(img, 0, 255).astype(np.uint8), truth


def generate(out_dir: Path, n: int, seed: int = 0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = {}
    for i in range(1, n + 1):
        img, truth = make_image(rng)
        name = f"synth_{i:03d}.png"
        cv2.imwrite(str(out_dir / name), img)
        rows[name] = truth
    write_labels(out_dir / "labels.csv", rows)
    print(f"wrote {n} images and labels.csv to {out_dir} "
          f"({sum(len(v) for v in rows.values())} objects)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(config.DATA_SYNTHETIC))
    args = p.parse_args()
    generate(Path(args.out), args.n, args.seed)


if __name__ == "__main__":
    main()