# Photo Setup Guide

How the dataset photos are taken. Keep every shot consistent.

## What you need

- A phone camera (JPEG photos; turn off HDR, flash and filters)
- A plain white card or paper that fills the whole frame
- Soft, even light with no hard shadows or glare (diffuse room light works)
- The three tools: socket, wrench, ratchet
- A US quarter (24.26 mm across) as the scale reference

## Shot rules

1. Hold the phone straight above the card, at about the same height every time (a stack of
   books or a tripod makes the scale much steadier than a hand-held phone).
2. The card must cover the whole frame. If the table shows at an edge, segmentation can break.
3. Lay all three tools and the quarter flat on the card, with a few centimeters between them.
   Nothing may touch another object.
4. Keep every tool and the quarter clear of the image edge. A tool cut off by the frame is
   dropped (the pipeline treats it as unreliable), so that photo then shows only 2 tools.
5. Keep the quarter on the card, away from the card's edge and from the tools.
6. Change positions and rotation angles between shots. Keep the socket on its side.
7. Lock focus and exposure by tapping and holding on the card, and keep the same zoom
   and orientation (portrait) for the whole session.

## Checking the photos

Copy the photos to `data/raw/s01/` and run:

    python3 scripts/check_dataset.py

Every photo should say `ok: 3 tools, coin NNN px`. A `CHECK` line says what is wrong:

- `2 tools found`: a tool touches the edge, or two tools merged. Retake.
- `4 tools found`: a tool split in two (bright reflection) or something extra is in the frame.
- `no coin found`: the quarter is shadowed, on the card edge, or touching a tool. Retake.

To see what the segmentation does on one photo:

    python3 scripts/debug_segmentation.py data/raw/s01/10.jpg

## How the scale works

The quarter is found as a circle on the bare card. Its width in pixels (about 120-130 px at the
working resolution) divided into 24.26 mm gives millimeters per pixel for that photo, so
the hand-held height can change between shots. Photos are shrunk to 1280 px on their
longest side when loaded, so the original phone resolution does not matter.

## Numbers to expect

- Dataset: photos of 3 tools each, hand-labeled with `labeling.py` (more than 100 labeled tools).
- Measurement error: about 3-4% (hand-held phone, flat coin, tall tools).

## Known trouble spots

- Chrome reflects the white card, so tool edges can fade into the background. The segmentation
  fills these gaps (see `CLOSE_KERNEL` in `config.py`).
- A dark shadow over the quarter can hide its outline.
- Very different lighting between sessions: use a new folder (`s02`) for a new setup.