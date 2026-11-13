"""Central configuration. Edit here, not in individual modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_LABELS = ROOT / "data" / "labels"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MANUAL_EXPOSURE = True
EXPOSURE_VALUE = -6        # backend-dependent (log2 s on many Windows/DShow cams)
WARMUP_FRAMES = 15         # frames discarded so the sensor settles

# Capture quality hints (live overlay thresholds)
MIN_SHARPNESS = 100.0      # variance of Laplacian
MAX_BG_STD = 8.0           # grayscale std dev of border region
MAX_CLIPPED_PCT = 1.0      # % of pixels at 0 or 255
BORDER_FRACTION = 0.08     # border strip used to estimate background

# Classes (edit once objects are chosen)
CLASS_NAMES = {0: "class_a", 1: "class_b", 2: "class_c"}

# Training
TRAIN_FRACTION = 0.9
RANDOM_SEED = 42
