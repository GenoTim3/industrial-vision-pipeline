"""Step 3: segmentation.

Otsu threshold -> objects forced to white (polarity decided from the image
border, which is assumed to be background) -> morphological clean-up ->
connected components. Result: an int32 image with a segment number per pixel
(0 = background, 1..N = segments).
"""
import cv2
import numpy as np

from . import config


def threshold(gray: np.ndarray) -> np.ndarray:
    """Binary mask (uint8, 0/255) with objects = 255."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Background = whatever dominates the border strip. If it is white, invert.
    h, w = binary.shape
    b = max(1, int(min(h, w) * 0.03))
    border = np.concatenate([binary[:b].ravel(), binary[-b:].ravel(),
                             binary[:, :b].ravel(), binary[:, -b:].ravel()])
    if border.mean() > 127:
        binary = cv2.bitwise_not(binary)

    k = config.MORPH_KERNEL
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)    # remove specks
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)   # fill pinholes
    return binary


def segment(gray: np.ndarray) -> np.ndarray:
    """Return an int32 label image: a segment number per pixel."""
    binary = threshold(gray)
    _, labels = cv2.connectedComponents(binary, connectivity=8)
    return labels.astype(np.int32)