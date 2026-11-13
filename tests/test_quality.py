import numpy as np
from vision_pipeline.quality import assess


def test_flat_image_metrics():
    img = np.full((100, 100, 3), 128, dtype=np.uint8)
    m = assess(img)
    assert m["bg_std"] == 0
    assert m["clipped_pct"] == 0
    assert abs(m["brightness"] - 128) < 1e-6
    assert m["sharpness"] == 0
