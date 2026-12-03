"""Show original with detected outlines next to the segmentation mask.

    python3 scripts/debug_segmentation.py data/raw/s01/img_001.png
"""
import sys

import cv2
import numpy as np

from vision_pipeline.enhancement import enhance
from vision_pipeline.io_utils import load_image
from vision_pipeline.pipeline import find_objects
from vision_pipeline.segmentation import threshold

img = load_image(sys.argv[1])
if img is None:
    raise SystemExit("cannot read image")

comps = find_objects(img)[2]
mask = threshold(enhance(img))

outlined = img.copy()
cv2.drawContours(outlined, [c.contour for c in comps], -1, (0, 255, 0), 3)
panel = np.hstack([outlined, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
scale = min(1.0, 1600 / panel.shape[1])
panel = cv2.resize(panel, None, fx=scale, fy=scale)

print(f"{len(comps)} objects detected")
cv2.imshow("outlines (left) | mask (right)", panel)
cv2.waitKey(0)