"""Step 6: manual labeling tool -> data/labels/labels.csv

For every unlabeled image, each detected object is highlighted in turn.
Keys:  0-9 = assign that class id | S = skip object | U = undo | Q = save & quit
Class ids come from CLASS_NAMES in config.py. Re-running resumes where you left off.

    python3 -m vision_pipeline.labeling --root data/raw
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from . import config
from .dataset import list_images, read_labels, write_labels
from .io_utils import load_image
from .pipeline import find_objects

MAX_DISPLAY_W = 1280


def draw(image, comps, current, scale):
    view = cv2.resize(image, None, fx=scale, fy=scale) if scale != 1 else image.copy()
    for i, c in enumerate(comps):
        cnt = (c.contour * scale).astype(np.int32)
        color, thick = ((0, 255, 255), 3) if i == current else ((160, 160, 160), 1)
        cv2.drawContours(view, [cnt], -1, color, thick)
    legend = "  ".join(f"{k}={v}" for k, v in config.CLASS_NAMES.items())
    cv2.putText(view, legend + "   S=skip U=undo Q=quit", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return view


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(config.DATA_RAW))
    p.add_argument("--labels", default=str(config.LABELS_CSV))
    args = p.parse_args()

    root = Path(args.root)
    labels = read_labels(args.labels)
    valid = {str(k) for k in config.CLASS_NAMES}

    for path in list_images(root):
        name = path.relative_to(root).as_posix()
        if name in labels:
            continue
        image = load_image(path)
        comps = find_objects(image)[2]
        scale = min(1.0, MAX_DISPLAY_W / image.shape[1], 850 / image.shape[0])
        rows, i = [], 0
        while i < len(comps):
            cv2.imshow("label (0-9, S, U, Q)", draw(image, comps, i, scale))
            key = chr(cv2.waitKey(0) & 0xFF).lower()
            if key == "q":
                write_labels(args.labels, labels)
                print("saved, bye")
                return
            if key == "u" and rows:
                rows.pop()
                i -= 1
                continue
            if key == "s":
                i += 1
                continue
            if key in valid:
                cx, cy = comps[i].centroid
                rows.append((cx, cy, int(key)))
                i += 1
        labels[name] = rows
        write_labels(args.labels, labels)
        print(f"{name}: {len(rows)} labeled "
              f"(total {sum(len(v) for v in labels.values())})")
    cv2.destroyAllWindows()
    print("all images labeled")


if __name__ == "__main__":
    main()