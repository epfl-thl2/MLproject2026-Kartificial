"""Replay a video and print item detections (for checking templates).

  python demo_try/test_item_detector.py --video ~/Desktop/video.mov --crop 0,184,3420,2106
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect_items import apply_crop, parse_crop
from hud_item import ItemAnnouncer, ItemDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--crop", type=parse_crop)
    ap.add_argument("--every", type=float, default=0.2)
    ap.add_argument("--show", action="store_true", help="OpenCV window with the item crop")
    args = ap.parse_args()

    det = ItemDetector()
    if not det.ready:
        sys.exit(
            "No templates found. Put JPEGs in demo_try/item_templates/<name>/ "
            "(run collect_items.py first)."
        )
    print("Items loaded:", ", ".join(det.templates))
    ann = ItemAnnouncer(det)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps * args.every)))
    i, t0 = 0, time.perf_counter()
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            frame = apply_crop(frame, args.crop)
            frame = cv2.resize(frame, (1920, 1080))
            result = det.predict(frame)
            ts = i / fps
            phrase = ann.observe(result, captured_at=ts)
            if phrase:
                print(f"{ts:6.1f}s  SAY  {phrase}  (score {result['score']:.2f})")
            elif result["item"]:
                print(f"{ts:6.1f}s  hold {result['item']}  (score {result['score']:.2f})")
            if args.show:
                view = result["crop"].copy()
                label = result["item"] or result.get("reason") or "uncertain"
                cv2.putText(view, f"{label} {result['score']:.2f}", (8, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("item", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        i += 1
    print(f"Done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
