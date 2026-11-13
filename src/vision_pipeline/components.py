"""Step 4: form components from the outer contours of segments.

Each spatially connected segment becomes one component (one object).
"""
from dataclasses import dataclass

import cv2
import numpy as np

from . import config


@dataclass
class Component:
    segment_id: int
    contour: np.ndarray            # (N,1,2) int32, outer contour
    bbox: tuple                    # x, y, w, h
    centroid: tuple                # cx, cy (contour moments)
    area: float


def extract_components(labels: np.ndarray,
                       min_area: float | None = None,
                       drop_border: bool | None = None) -> list[Component]:
    """One Component per segment, ordered by segment id (raster order)."""
    min_area = config.MIN_COMPONENT_AREA if min_area is None else min_area
    drop_border = config.DROP_BORDER_TOUCHING if drop_border is None else drop_border
    h, w = labels.shape
    pixel_counts = np.bincount(labels.ravel())
    comps: list[Component] = []

    for seg_id in range(1, len(pixel_counts)):
        if pixel_counts[seg_id] < min_area:         # cheap pre-filter
            continue
        mask = (labels == seg_id).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if drop_border and (x == 0 or y == 0 or x + bw >= w or y + bh >= h):
            continue
        m = cv2.moments(contour)
        centroid = (m["m10"] / m["m00"], m["m01"] / m["m00"])
        comps.append(Component(seg_id, contour, (x, y, bw, bh), centroid, area))
    return comps