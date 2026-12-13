"""Extract ranking HUD crops from a race video to build templates.

  python demo_try/collect_ranks.py --video ~/Desktop/race.mov --crop 0,182,3420,2106

Then sort JPEGs in demo_try/rank_crops/ into demo_try/rank_templates/<1-12>/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect_items import apply_crop, parse_crop
from hud_rank import RANK_BOX, crop_rank


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--crop", type=parse_crop, help="game area x0,y0,x1,y1 before resize to 1920x1080")
    ap.add_argument("--every", type=float, default=0.4, help="seconds between saved crops")
    ap.add_argument("--out", type=Path, default=Path("demo_try/rank_crops"))
    ap.add_argument("--limit", type=int, default=0, help="max crops (0 = all)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps * args.every)))
    args.out.mkdir(parents=True, exist_ok=True)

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
            crop = crop_rank(frame, RANK_BOX)
            if saved == 0:
                view = frame.copy()
                x0, y0, x1, y1 = RANK_BOX
                cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0), 3)
                cv2.imwrite(str(preview_path), cv2.resize(view, (960, 540)))
            cv2.imwrite(str(args.out / f"rank_{saved:04d}.jpg"), crop)
            saved += 1
            if args.limit and saved >= args.limit:
                break
        i += 1
    print(f"Saved {saved} crops in {args.out}")
    print(f"Check the green box: {preview_path}")
    print("Sort them into demo_try/rank_templates/<place>/  e.g. 1/  2/  3/")
    print("Then:  python demo_try/test_rank_detector.py --video ... --crop ...")


if __name__ == "__main__":
    main()
