# Classical Industrial Vision Pipeline

Identify and classify small objects from explicitly constructed features.
Python, OpenCV, NumPy (scikit-learn only for the classifier).

## Pipeline
1. Data acquisition (`capture.py`)  <- done
2. Image enhancement (`enhancement.py`)
3. Segmentation (`segmentation.py`)
4. Component extraction (`components.py`)
5. Feature extraction (`features.py`)
6. Manual labeling (`labeling.py`)
7. Train classifier (`train.py`)
8. Evaluate classifier (`evaluate.py`)
9. Production pipeline (`pipeline.py`)

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Capture images
```bash
python -m vision_pipeline.capture --camera 0 --session s01
```
Keys: `SPACE` save frame, `Q` quit. See `docs/setup_guide.md` for the physical rig.

## Layout
```
data/raw/        captured images (one folder per session)
data/processed/  enhanced / segmented outputs
data/labels/     labels.csv (object id -> class)
models/          trained classifier
outputs/         pipeline results, figures
src/vision_pipeline/  source modules
tests/           pytest tests
docs/            setup guide, class definitions
```

## Team workflow
- Branch per feature, open PRs into `main`.
- Do not commit large raw image dumps; agree on a shared drive or Git LFS.
- Keep `config.py` the single source of truth for parameters.
