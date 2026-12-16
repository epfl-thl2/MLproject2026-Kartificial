"""Replay a video and print ranking detections.

  python demo_try/test_rank_detector.py --video race.mov --crop 0,182,3420,2106
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect_items import apply_crop, parse_crop
from hud_rank import RankAnnouncer, crop_rank
from ml.ranking import RankSensor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--crop", type=parse_crop)
    ap.add_argument("--every", type=float, default=0.125)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    ts = 0.0

    def clock():
        return ts

    ann = RankAnnouncer(RankSensor.load(clock=clock), clock=clock, rng=random.Random(0))
    print("Loaded verified Ranking Sensor V3 templates")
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
            ts = i / fps
            phrase = ann.update(frame, captured_at=ts)
            if phrase:
                print(f"{ts:6.1f}s  SAY  {phrase}  (score {ann.last_score:.2f})")
            elif ann.last_raw:
                print(f"{ts:6.1f}s  hold {ann.last_raw}  (score {ann.last_score:.2f})")
            if args.show:
                view = result["crop"].copy()
                label = ann.last_raw or "?"
                cv2.putText(view, f"{label} {result['score']:.2f}", (8, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("rank", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        i += 1
    cap.release()
    if args.show:
        cv2.destroyAllWindows()
    print(f"Done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
