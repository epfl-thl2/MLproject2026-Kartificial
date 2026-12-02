"""Produce P1 minimap coordinates for one pretrimmed race at 5 Hz."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from .preprocess import reference_pixels
from .video import frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--icon", type=Path, required=True, help="An RGB crop of the correct player's icon in reference pixels")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--roi", type=int, nargs=4, default=(1380, 520, 1860, 960))
    parser.add_argument("--geometry", choices=("auto", "fullscreen", "reference"), default="auto")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    x0, y0, x1, y1 = args.roi
    icon = cv2.imread(str(args.icon))
    if (icon is None or not np.std(icon) or not (0 <= x0 < x1 <= 1920 and 0 <= y0 < y1 <= 1012)
            or icon.shape[0] > y1-y0 or icon.shape[1] > x1-x0):
        parser.error("Icon must be readable and fit inside the reference-coordinate ROI")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "minimap_track.csv").open("x", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("frame", "segment", "x", "y", "score"))
        for i, image in enumerate(frames(args.video, args.ffmpeg), start=1):
            roi = reference_pixels(image, args.geometry)[y0:y1, x0:x1, ::-1].copy()
            response = cv2.matchTemplate(roi, icon, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(np.where(np.isfinite(response), response, -1))
            writer.writerow((f"frame_{i:06d}.jpg", 0, x0+x+icon.shape[1]//2, y0+y+icon.shape[0]//2, round(score, 3)))


if __name__ == "__main__":
    main()
