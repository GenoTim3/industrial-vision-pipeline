"""Step 2: image enhancement.

Grayscale -> median filter (impulse noise) -> bilateral filter (noise removal
that keeps edges sharp) -> optional CLAHE (local histogram equalization).
"""
import cv2
import numpy as np

from . import config


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def enhance(image: np.ndarray, use_clahe: bool | None = None) -> np.ndarray:
    """Return an enhanced uint8 grayscale image."""
    use_clahe = config.USE_CLAHE if use_clahe is None else use_clahe
    out = to_gray(image)
    out = cv2.medianBlur(out, config.MEDIAN_KSIZE)
    out = cv2.bilateralFilter(out, config.BILATERAL_D,
                              config.BILATERAL_SIGMA_COLOR,
                              config.BILATERAL_SIGMA_SPACE)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=config.CLAHE_CLIP,
                                tileGridSize=(config.CLAHE_TILE, config.CLAHE_TILE))
        out = clahe.apply(out)
    return out