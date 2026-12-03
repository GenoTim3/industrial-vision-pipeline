"""Central configuration. Edit here, not in individual modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_LABELS = ROOT / "data" / "labels"
DATA_SYNTHETIC = ROOT / "data" / "synthetic"
LABELS_CSV = DATA_LABELS / "labels.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "classifier.npz"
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
CLASS_NAMES = {0: "socket", 1: "wrench", 2: "ratchet"}

# Training
TRAIN_FRACTION = 0.9
RANDOM_SEED = 42

# Enhancement (step 2)
MEDIAN_KSIZE = 5               # odd; removes salt-and-pepper noise
BILATERAL_D = 9                # edge-preserving smoothing
BILATERAL_SIGMA_COLOR = 50
BILATERAL_SIGMA_SPACE = 50
USE_CLAHE = False              # enable if lighting is uneven / low contrast
CLAHE_CLIP = 2.0
CLAHE_TILE = 8

# Segmentation (step 3)
MORPH_KERNEL = 3               # open/close kernel size to clean the mask
CLOSE_KERNEL = 29              # bridges chrome highlights inside objects (27-31 work; 33+ merges tools)

# Components (step 4)
MIN_COMPONENT_AREA = 1500      # px at 1280 scale, ignore specks smaller than this
DROP_BORDER_TOUCHING = True    # objects cut off by the frame are unreliable

# Labels -> components matching (step 6/7)
LABEL_MATCH_TOL_PX = 12        # max centroid distance to match a label to a component

# Image loading
MAX_IMAGE_SIDE = 1280          # phone photos are downscaled to this on load

# Scale reference: a coin lying flat on the card (measurement)
COIN_MODE = "circle"           # "circle": silver coin (quarter) found as a circle
                               # "color":  copper coin (penny) found by its orange color
COIN_DIAMETER_MM = 24.26       # quarter. (penny = 19.05, nickel = 21.21, dime = 17.91)
EXCLUDE_COIN = True            # remove the coin from the list of objects
MM_PER_PX = None               # set a number to skip coin detection (only for a fixed camera)

# circle mode
COIN_RADIUS_PX = (30, 90)      # expected coin radius range at 1280 px scale
COIN_HOUGH_PARAM2 = 40         # lower = more circle candidates
COIN_MIN_EDGE_COVERAGE = 0.5   # fraction of the circle outline that must sit on an edge
COIN_MAX_TOOL_OVERLAP = 0.08   # up to this much of the coin may be picked up as "tool"
COIN_MAX_BLOB_RATIO = 1.6      # ...beyond that, the blob it overlaps must be coin-sized
                               # (blob area / circle area), otherwise the circle is part of a tool

# color mode
COIN_HSV_LOW = (5, 70, 60)     # copper hue/saturation/value range (OpenCV HSV, H 0-179)
COIN_HSV_HIGH = (25, 255, 255)
COIN_MIN_AREA = 1500           # px at 1280 scale
COIN_MIN_CIRCULARITY = 0.80    # 1.0 = perfect circle
