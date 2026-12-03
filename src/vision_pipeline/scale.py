"""Pixel-to-millimeter scale from a coin lying flat on the card.

Two ways to find the coin (config.COIN_MODE):
  "circle"  silver coin (quarter): a circle with a strong outline. Circles inside a
            tool (much bigger blob) or with a faint outline (shadow, glare) are rejected.
  "color"   copper coin (penny): a round orange blob. Copper is saturated while
            the card is gray/white and the tools are chrome.
Put the coin in the frame, away from the image edge and from every tool.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from .enhancement import enhance
from .segmentation import threshold


@dataclass
class Coin:
    cx: float
    cy: float
    diameter_px: float

    @property
    def mm_per_px(self) -> float:
        return config.COIN_DIAMETER_MM / self.diameter_px

    def contains(self, point, margin: float = 1.3) -> bool:
        """True if a point lies within the coin (with some slack)."""
        return math.hypot(point[0] - self.cx, point[1] - self.cy) < margin * self.diameter_px / 2


# ---------------------------------------------------------------- color mode
def coin_mask(image_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(config.COIN_HSV_LOW), np.array(config.COIN_HSV_HIGH))
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)    # drop specks (rust, red ring)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, big)     # merge the coin's relief detail


def _find_coin_color(image_bgr: np.ndarray) -> Coin | None:
    contours, _ = cv2.findContours(coin_mask(image_bgr), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for c in contours:
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        if area < config.COIN_MIN_AREA or perimeter == 0:
            continue
        if 4 * math.pi * area / perimeter ** 2 < config.COIN_MIN_CIRCULARITY:
            continue
        if area > best_area:
            best, best_area = c, area
    if best is None:
        return None
    (cx, cy), _ = cv2.minEnclosingCircle(best)
    return Coin(cx, cy, 2.0 * math.sqrt(best_area / math.pi))


# --------------------------------------------------------------- circle mode
def _edge_coverage(edges: np.ndarray, cx: float, cy: float, r: float, n: int = 120) -> float:
    """Fraction of the circle outline (inside the image) that lies on an edge pixel."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = np.round(cx + r * np.cos(a)).astype(int)
    y = np.round(cy + r * np.sin(a)).astype(int)
    ok = (x >= 0) & (x < edges.shape[1]) & (y >= 0) & (y < edges.shape[0])
    return float((edges[y[ok], x[ok]] > 0).mean()) if ok.any() else 0.0


def _find_coin_circle(image_bgr: np.ndarray, tool_mask: np.ndarray) -> Coin | None:
    gray = cv2.medianBlur(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), 5)
    lo, hi = config.COIN_RADIUS_PX
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=80, param1=120,
                               param2=config.COIN_HOUGH_PARAM2, minRadius=lo, maxRadius=hi)
    if circles is None:
        return None
    edges = cv2.dilate(cv2.Canny(gray, 50, 120), np.ones((3, 3), np.uint8))
    _, blobs, stats, _ = cv2.connectedComponentsWithStats((tool_mask > 0).astype(np.uint8),
                                                          connectivity=8)
    for cx, cy, r in circles[0]:                       # strongest candidates first
        disc = np.zeros(gray.shape, np.uint8)
        cv2.circle(disc, (int(cx), int(cy)), int(r), 255, -1)
        area = np.count_nonzero(disc)
        if area == 0:
            continue
        under = np.unique(blobs[disc > 0])
        under = under[under > 0]                        # segments this circle touches
        covered = np.count_nonzero((tool_mask > 0) & (disc > 0)) / area
        if covered > config.COIN_MAX_TOOL_OVERLAP:
            # Part of the coin may be segmented as a dark blob. That is fine if the blob
            # is about coin-sized; a circle inside a much bigger blob is part of a tool.
            if stats[under, cv2.CC_STAT_AREA].max() > config.COIN_MAX_BLOB_RATIO * area:
                continue
        if _edge_coverage(edges, cx, cy, r) < config.COIN_MIN_EDGE_COVERAGE:
            continue                                    # faint outline: shadow or glare
        return Coin(float(cx), float(cy), 2.0 * float(r))
    return None


# ----------------------------------------------------------------- public
def find_coin(image_bgr: np.ndarray, tool_mask: np.ndarray | None = None) -> Coin | None:
    """Return the scale coin, or None if there is none.

    tool_mask: optional 2D array, > 0 where the tools are (circle mode computes it if absent).
    """
    if image_bgr.ndim != 3:
        return None
    if config.COIN_MODE == "color":
        return _find_coin_color(image_bgr)
    if tool_mask is None:
        tool_mask = threshold(enhance(image_bgr))
    return _find_coin_circle(image_bgr, tool_mask)