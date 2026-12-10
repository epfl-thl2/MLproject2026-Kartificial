"""Extract item-circle crops from a race video to build templates.

Examples (from repo root):
  # clean capture already cropped to the game area
  python demo_try/collect_items.py --video ~/Desktop/video.mov --crop 0,184,3420,2106

  # iPhone footage
  python demo_try/collect_items.py --video ~/Downloads/IMG_3928.MOV --crop 25,-32,1850,995

  # already-rectified 16:9 recording
  python demo_try/collect_items.py --video race.mp4

Then sort the JPEGs in demo_try/item_crops/ into demo_try/item_templates/<name>/
(e.g. banana/, mushroom/, triple_mushroom/, empty/).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hud_item import ITEM_BOX, crop_item


def parse_crop(text: str | None):
    if not text:
        return None
    parts = [int(x) for x in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("crop must be x0,y0,x1,y1")
    return tuple(parts)


def apply_crop(frame, box):
    if box is None:
        return frame
    x0, y0, x1, y1 = box
    h, w = frame.shape[:2]
    # same padding behaviour as app.sources._crop for negative coords
    top, left = max(-y0, 0), max(-x0, 0)
    bottom, right = max(y1 - h, 0), max(x1 - w, 0)
    if top or left or bottom or right:
        frame = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
        y0, x0 = y0 + top, x0 + left
        y1, x1 = y1 + top, x1 + left
    return frame[y0:y1, x0:x1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--crop", type=parse_crop, help="game area x0,y0,x1,y1 before resize to 1920x1080")
    ap.add_argument("--every", type=float, default=0.4, help="seconds between saved crops")
    ap.add_argument("--out", type=Path, default=Path("demo_try/item_crops"))
    ap.add_argument("--limit", type=int, default=0, help="max crops (0 = all)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps * args.every)))
    args.out.mkdir(parents=True, exist_ok=True)

    # preview grid of the crop box on first kept frame
    preview_path = args.out / "_preview_box.jpg"
    i, saved = 0, 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            frame = apply_crop(frame, args.crop)
            frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)
            crop = crop_item(frame, ITEM_BOX)
            if saved == 0:
                view = frame.copy()
                x0, y0, x1, y1 = ITEM_BOX
                cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0), 3)
                cv2.imwrite(str(preview_path), cv2.resize(view, (960, 540)))
            name = args.out / f"item_{saved:04d}.jpg"
            cv2.imwrite(str(name), crop)
            saved += 1
            if args.limit and saved >= args.limit:
                break
        i += 1
    print(f"Saved {saved} crops in {args.out}")
    print(f"Check the green box: {preview_path}")
    print("Sort them into demo_try/item_templates/<item_name>/ then test with:")
    print("  python demo_try/test_item_detector.py --video ... --crop ...")


if __name__ == "__main__":
    main()
