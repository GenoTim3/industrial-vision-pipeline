"""Step 5: classical features from a component's contour (OpenCV only).

Size features (area, perimeter, eq_diameter) are in pixels, so they are only
comparable while the camera height/zoom stays fixed. That is intended.
"""
import math

import cv2
import numpy as np

FEATURE_NAMES = [
    "area", "perimeter", "eq_diameter",
    "circularity", "aspect_ratio", "extent", "solidity", "eccentricity",
    "hu1", "hu2", "hu3", "hu4", "hu5", "hu6", "hu7",
]


def extract_features(contour: np.ndarray) -> np.ndarray:
    """Return a float64 vector ordered like FEATURE_NAMES."""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    eq_diameter = math.sqrt(4.0 * area / math.pi)
    circularity = 4.0 * math.pi * area / (perimeter ** 2) if perimeter > 0 else 0.0

    (_, _), (rw, rh), _ = cv2.minAreaRect(contour)          # rotation invariant
    long_side, short_side = max(rw, rh), max(min(rw, rh), 1e-6)
    aspect_ratio = long_side / short_side
    extent = area / (rw * rh) if rw * rh > 0 else 0.0       # fill of min-area rect

    hull_area = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull_area if hull_area > 0 else 0.0

    m = cv2.moments(contour)
    if m["m00"] > 0:
        mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
        root = math.sqrt(((mu20 - mu02) / 2.0) ** 2 + mu11 ** 2)
        l1, l2 = (mu20 + mu02) / 2.0 + root, (mu20 + mu02) / 2.0 - root
        eccentricity = math.sqrt(max(0.0, 1.0 - l2 / l1)) if l1 > 0 else 0.0
    else:
        eccentricity = 0.0

    hu = cv2.HuMoments(m).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)    # compress huge range

    return np.array([area, perimeter, eq_diameter, circularity, aspect_ratio,
                     extent, solidity, eccentricity, *hu_log], dtype=np.float64)