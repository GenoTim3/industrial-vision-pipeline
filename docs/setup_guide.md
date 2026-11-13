# Camera & Lighting Setup

## Rig
- **Camera**: fixed, mounted top-down (pointing straight at the table), on a tripod/copy stand/rigid arm. Nothing moves between shots.
- **Height**: high enough that the whole background fills the frame with a margin; typically 30-50 cm.
- **Focus**: set manually once on the object plane, then lock it. Disable autofocus.
- **Exposure / white balance**: manual and locked. Auto settings change between shots and ruin feature consistency.
- **Resolution**: 1280x720 or higher. Keep it identical for the whole dataset.

## Background
- Uniform, matte, non-reflective, and high contrast to the objects.
- Preferred: white/light-grey matte paper with dark objects, or black felt/card with light objects.
- Avoid glossy surfaces and wrinkles; tape the sheet flat.

## Lighting
- Goal: even illumination, no hard shadows, no specular hot spots.
- Option A (easiest): two diffuse lamps at ~45 degrees on opposite sides, with a sheet of paper as diffuser.
- Option B (best for silhouettes): backlight. Translucent white sheet over a lightbox/tablet showing a white screen; objects appear as dark silhouettes. Gives very clean segmentation and shape features.
- Block ambient window light or use a box/cloth enclosure so lighting is repeatable.
- Avoid flicker: use LED or daylight-balanced bulbs, not cheap PWM-dimmed lamps (watch for banding at short exposures).

## Scale reference
Tape a ruler or mark a known distance in the frame once (a separate calibration shot). Lets you convert pixels to mm for area/length features.

## Objects
- 2-5 classes, separable **by shape**: e.g. hex nuts, washers, screws, bolts, keys, paperclips, coins of different sizes, guitar picks.
- Place 3-10 objects per image, **not touching or overlapping** (the pipeline assumes perfect separation).
- Vary positions and rotations between shots. Include a few of each class per image.
- Target: 10-50 images that together contain **>100 labeled objects**.

## Acquisition checklist
- [ ] Camera locked down, focus/exposure/WB manual
- [ ] Empty-background shot saved (`--session s01`, first frame, label it `background`)
- [ ] Brightness not clipped (live preview reports clipped %)
- [ ] Background uniformity score is low
- [ ] Sharpness score is stable across shots
- [ ] Objects separated, none touching the image border
