# Classical Industrial Vision Pipeline

A classical (non-deep-learning) vision pipeline in Python, built on OpenCV and NumPy.
It finds small chrome tools lying on a white card, classifies them by shape
(socket, wrench, ratchet) from hand-built features, and measures each tool's
length and the gaps between tools in millimeters using a quarter as a scale reference.

## Pipeline

| Step | What it does | File |
|---|---|---|
| 1. Data acquisition | Phone photos of 3 tools + a quarter on a white card; quality check | `docs/setup_guide.md`, `scripts/check_dataset.py` |
| 2. Image enhancement | Grayscale, median filter, bilateral filter | `enhancement.py` |
| 3. Segmentation | Otsu threshold, morphology, hole filling, segment number per pixel | `segmentation.py` |
| 4. Components | One outer contour per segment (drops specks, edge-touching tools, the coin) | `components.py` |
| 5. Features | 15 OpenCV features: area, perimeter, circularity, aspect ratio, solidity, Hu moments, ... | `features.py` |
| 6. Manual labeling | Keyboard labeling tool, one key per class | `labeling.py` |
| 7. Train | 90/10 stratified split, decision tree or kNN (written in NumPy) | `train.py`, `classifier.py`, `dataset.py` |
| 8. Evaluate | Accuracy, confusion matrix, precision/recall, k-fold CV | `evaluate.py` |
| 9. Production pipeline | enhance, segment, components, features, classify | `pipeline.py` |
| Extra: measurement | Pixel-to-mm scale from the quarter; tool lengths and gaps | `scale.py`, `measure.py` |

All source files are in `src/vision_pipeline/`.

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -e .
    python3 -m pytest -q          # optional: run the tests

Requirements: Python 3.10+, NumPy, OpenCV (`opencv-python`). pytest is only for the tests.

## Using it

    python3 scripts/check_dataset.py                      # every photo: coin found? 3 tools found?
    python3 -m vision_pipeline.labeling                   # label tools: 0 socket, 1 wrench, 2 ratchet
    python3 -m vision_pipeline.train --model tree         # or --model knn
    python3 -m vision_pipeline.evaluate --cv 5            # validation accuracy + 5-fold CV
    python3 -m vision_pipeline.pipeline data/raw/s01/10.jpg --show     # classify one photo
    python3 -m vision_pipeline.measure  data/raw/s01/10.jpg --show     # classes + lengths + gaps in mm

Labeling keys: `0`/`1`/`2` assign a class, `S` skips, `U` undoes, `Q` saves and quits.
Re-running the labeling tool only asks about photos that are not labeled yet.

No photos yet? `python3 -m vision_pipeline.synthetic --n 25` makes fake labeled images, and
`python3 -m vision_pipeline.train --images data/synthetic --labels data/synthetic/labels.csv`
trains on them.

## Project layout

    data/raw/s01/          photos (not in git: share through a shared drive)
    data/labels/           labels.csv (in git)
    models/                trained models (.npz, not in git)
    outputs/figures/       result images and evaluation output for the report
    docs/                  setup_guide.md (camera, card, lighting, shooting rules)
    scripts/               check_dataset.py, debug_segmentation.py
    src/vision_pipeline/   the pipeline
    tests/                 pytest tests

All tunable settings (filter sizes, thresholds, class names, coin size) are in
`src/vision_pipeline/config.py`.

## Working as a team

- Photos are too large for git. Put the shared photos in `data/raw/s01/` with the same
  filenames, because `labels.csv` refers to photos by name.
- Pull before you start, commit small changes, and agree who edits which file.
- Trained models are not committed. After pulling, run `python3 -m vision_pipeline.train`.

## Notes and limitations

- **One physical tool per class.** The same three tools appear in the training and validation
  sets, so accuracy is optimistic. It shows the pipeline works, not that it generalizes to other tools.
- **Chrome fools a simple threshold.** Bright highlights can split a tool in two, so
  segmentation closes gaps with a 29 px kernel (27-31 works, 33+ merges neighboring tools).
- **Measurements are approximate.** The phone is hand-held and the quarter is the only scale
  reference, so expect roughly 3-4% error on lengths and gaps. Tall tools look slightly larger
  than the flat coin.
- **Step 4 has extra rules.** Besides one contour per segment, it ignores tiny specks, tools
  touching the image edge (cut off, so unreliable), and the scale coin.
- **The classifier is written from scratch in NumPy** (CART decision tree and kNN) so it works
  with any OpenCV version. OpenCV 5's pip build no longer ships `cv2.ml`.
- `capture.py` (live webcam capture) is not used: the photos come from a phone.