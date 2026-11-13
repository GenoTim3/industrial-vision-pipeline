"""Live capture tool: preview with quality overlay, SPACE saves, Q quits.

Usage:
    python -m vision_pipeline.capture --camera 0 --session s01
"""
import argparse
import csv
import time
from pathlib import Path

import cv2

from . import config
from .quality import assess


def open_camera(index, width, height, manual_exposure, exposure):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    if manual_exposure:
        # Property values are backend specific: 0.25 = manual on V4L2,
        # 1 = manual on some DirectShow drivers. Try both.
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    for _ in range(config.WARMUP_FRAMES):
        cap.read()
    return cap


def next_index(folder: Path, prefix: str) -> int:
    existing = list(folder.glob(f"{prefix}_*.png"))
    return len(existing) + 1


def draw_overlay(frame, metrics):
    out = frame.copy()
    checks = [
        (f"sharp {metrics['sharpness']:.0f}", metrics["sharpness"] >= config.MIN_SHARPNESS),
        (f"bright {metrics['brightness']:.0f}", 40 <= metrics["brightness"] <= 230),
        (f"clip {metrics['clipped_pct']:.2f}%", metrics["clipped_pct"] <= config.MAX_CLIPPED_PCT),
        (f"bg std {metrics['bg_std']:.1f}", metrics["bg_std"] <= config.MAX_BG_STD),
    ]
    for i, (text, ok) in enumerate(checks):
        color = (0, 200, 0) if ok else (0, 0, 255)
        cv2.putText(out, text, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    h, w = out.shape[:2]
    bh, bw = int(h * config.BORDER_FRACTION), int(w * config.BORDER_FRACTION)
    cv2.rectangle(out, (bw, bh), (w - bw, h - bh), (255, 200, 0), 1)  # border-strip guide
    return out


def main():
    p = argparse.ArgumentParser(description="Capture images for the vision dataset.")
    p.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    p.add_argument("--session", default="s01", help="Subfolder under data/raw/")
    p.add_argument("--prefix", default="img")
    p.add_argument("--width", type=int, default=config.FRAME_WIDTH)
    p.add_argument("--height", type=int, default=config.FRAME_HEIGHT)
    p.add_argument("--exposure", type=float, default=config.EXPOSURE_VALUE)
    p.add_argument("--auto-exposure", action="store_true", help="Leave exposure on auto (not recommended)")
    args = p.parse_args()

    out_dir = config.DATA_RAW / args.session
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "capture_log.csv"
    new_log = not log_path.exists()

    cap = open_camera(args.camera, args.width, args.height,
                      not args.auto_exposure, args.exposure)
    idx = next_index(out_dir, args.prefix)
    print(f"Saving to {out_dir}. SPACE = save, Q = quit.")

    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_log:
            writer.writerow(["filename", "timestamp", "sharpness", "brightness", "clipped_pct", "bg_std"])
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Frame grab failed.")
                break
            metrics = assess(frame, config.BORDER_FRACTION)
            cv2.imshow("capture (SPACE=save, Q=quit)", draw_overlay(frame, metrics))
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                name = f"{args.prefix}_{idx:03d}.png"
                cv2.imwrite(str(out_dir / name), frame)  # lossless, unannotated frame
                writer.writerow([name, time.strftime("%Y-%m-%d %H:%M:%S"),
                                 f"{metrics['sharpness']:.1f}", f"{metrics['brightness']:.1f}",
                                 f"{metrics['clipped_pct']:.3f}", f"{metrics['bg_std']:.2f}"])
                f.flush()
                print(f"saved {name}")
                idx += 1
            elif key in (ord("q"), 27):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
