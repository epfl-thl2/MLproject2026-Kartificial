"""Interactively place the item crop box on a video frame.

Controls:
  click-drag     move the box
  scroll / +/-   resize
  [ ]            nudge size by 4 px
  arrows         nudge position by 4 px
  s              save ITEM_BOX into hud_item.py and write a preview
  r              reset to current value in hud_item.py
  q / Esc        quit without saving

Example:
  python demo_try/tune_item_box.py --video ~/Desktop/video.mov --crop 0,184,3420,2106
  python demo_try/tune_item_box.py --video ~/Downloads/IMG_3928.MOV --crop 25,-32,1850,995
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect_items import apply_crop, parse_crop
import hud_item

HERE = Path(__file__).resolve().parent
HUD_PY = HERE / "hud_item.py"


def load_frame(video: Path, crop, t_s: float):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t_s * 1000)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Could not read frame")
    frame = apply_crop(frame, crop)
    return cv2.resize(frame, (1920, 1080))


def clamp_box(box):
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(1920, x1), min(1080, y1)
    if x1 - x0 < 40:
        x1 = x0 + 40
    if y1 - y0 < 40:
        y1 = y0 + 40
    return [x0, y0, min(1920, x1), min(1080, y1)]


def save_box(box):
    text = HUD_PY.read_text(encoding="utf-8")
    repl = f"ITEM_BOX = ({box[0]}, {box[1]}, {box[2]}, {box[3]})  # x0, y0, x1, y1"
    new, n = re.subn(r"ITEM_BOX = \([^)]+\)[^\n]*", repl, text, count=1)
    if n != 1:
        sys.exit("Could not find ITEM_BOX in hud_item.py")
    HUD_PY.write_text(new, encoding="utf-8")
    print(f"Saved {repl}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--crop", type=parse_crop)
    ap.add_argument("--time", type=float, default=2.4, help="timestamp in seconds")
    args = ap.parse_args()

    frame = load_frame(args.video, args.crop, args.time)
    box = list(hud_item.ITEM_BOX)
    drag = None  # (ox, oy, box0)

    win = "tune item box — s save, q quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 540)

    def on_mouse(event, x, y, flags, _):
        nonlocal drag, box
        # mouse coords are in window space roughly; use full-res mapping via display scale
        # We draw on a scaled view: map clicks back to 1920x1080
        # Actual mapping done in loop via last_scale; store raw and convert there.
        on_mouse.last = (event, x, y, flags)

    on_mouse.last = None
    cv2.setMouseCallback(win, on_mouse)

    scale = 0.5
    while True:
        view = cv2.resize(frame, (int(1920 * scale), int(1080 * scale)))
        x0, y0, x1, y1 = [int(v * scale) for v in box]
        cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0), 2)
        crop = frame[box[1]:box[3], box[0]:box[2]]
        thumb = cv2.resize(crop, (180, 180)) if crop.size else None
        if thumb is not None:
            view[10:190, view.shape[1] - 190:view.shape[1] - 10] = thumb
            cv2.rectangle(view, (view.shape[1] - 190, 10), (view.shape[1] - 10, 190), (0, 255, 0), 1)
        label = f"ITEM_BOX=({box[0]}, {box[1]}, {box[2]}, {box[3]})  (+/- size, arrows move, s save)"
        cv2.putText(view, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow(win, view)

        if on_mouse.last is not None:
            event, mx, my, flags = on_mouse.last
            on_mouse.last = None
            fx, fy = int(mx / scale), int(my / scale)
            if event == cv2.EVENT_LBUTTONDOWN:
                drag = (fx, fy, box.copy())
            elif event == cv2.EVENT_MOUSEMOVE and drag is not None and (flags & cv2.EVENT_FLAG_LBUTTON):
                dx, dy = fx - drag[0], fy - drag[1]
                b0 = drag[2]
                w, h = b0[2] - b0[0], b0[3] - b0[1]
                box = clamp_box([b0[0] + dx, b0[1] + dy, b0[0] + dx + w, b0[1] + dy + h])
            elif event == cv2.EVENT_LBUTTONUP:
                drag = None
            elif event == cv2.EVENT_MOUSEWHEEL:
                delta = 4 if flags > 0 else -4
                cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
                box = clamp_box([cx - (box[2] - box[0]) // 2 - delta,
                                 cy - (box[3] - box[1]) // 2 - delta,
                                 cx + (box[2] - box[0]) // 2 + delta,
                                 cy + (box[3] - box[1]) // 2 + delta])

        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            save_box(box)
            out = HERE / "item_crops"
            out.mkdir(exist_ok=True)
            preview = frame.copy()
            cv2.rectangle(preview, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 3)
            cv2.imwrite(str(out / "_preview_box.jpg"), cv2.resize(preview, (960, 540)))
            cv2.imwrite(str(out / "_preview_crop.jpg"), frame[box[1]:box[3], box[0]:box[2]])
            print(f"Preview: {out / '_preview_box.jpg'} and {out / '_preview_crop.jpg'}")
        if key == ord("r"):
            box = list(hud_item.ITEM_BOX)
            print("Reset to", box)
        if key in (ord("+"), ord("=")):
            box = clamp_box([box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4])
        if key in (ord("-"), ord("_")):
            box = clamp_box([box[0] + 4, box[1] + 4, box[2] - 4, box[3] - 4])
        if key == ord("["):
            box = clamp_box([box[0] + 2, box[1] + 2, box[2] - 2, box[3] - 2])
        if key == ord("]"):
            box = clamp_box([box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2])
        if key == 81 or key == 2:   # left
            box = clamp_box([box[0] - 4, box[1], box[2] - 4, box[3]])
        if key == 83 or key == 3:   # right
            box = clamp_box([box[0] + 4, box[1], box[2] + 4, box[3]])
        if key == 82 or key == 0:   # up
            box = clamp_box([box[0], box[1] - 4, box[2], box[3] - 4])
        if key == 84 or key == 1:   # down
            box = clamp_box([box[0], box[1] + 4, box[2], box[3] + 4])

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
