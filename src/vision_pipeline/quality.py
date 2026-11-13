"""Image quality metrics used to check the acquisition setup."""
import cv2
import numpy as np


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian; higher is sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def mean_brightness(gray: np.ndarray) -> float:
    return float(gray.mean())


def clipped_percent(gray: np.ndarray) -> float:
    """Percent of pixels saturated at 0 or 255."""
    return float(100.0 * np.count_nonzero((gray == 0) | (gray == 255)) / gray.size)


def border_std(gray: np.ndarray, fraction: float = 0.08) -> float:
    """Std dev of intensity in a border strip (assumed to be empty background).

    Low value = uniform background/lighting.
    """
    h, w = gray.shape
    bh, bw = max(1, int(h * fraction)), max(1, int(w * fraction))
    mask = np.ones_like(gray, dtype=bool)
    mask[bh:h - bh, bw:w - bw] = False
    return float(gray[mask].std())


def assess(frame: np.ndarray, border_fraction: float = 0.08) -> dict:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return {
        "sharpness": sharpness(gray),
        "brightness": mean_brightness(gray),
        "clipped_pct": clipped_percent(gray),
        "bg_std": border_std(gray, border_fraction),
    }
