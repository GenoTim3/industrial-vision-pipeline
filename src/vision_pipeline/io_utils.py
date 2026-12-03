"""Single place images are loaded, so every module sees the same pixel scale."""
import cv2

from . import config


def load_image(path):
    """Read an image (EXIF rotation applied) and shrink so the long side <= MAX_IMAGE_SIDE."""
    img = cv2.imread(str(path))
    if img is None:
        return None
    scale = config.MAX_IMAGE_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img