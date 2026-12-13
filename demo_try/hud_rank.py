"""Detect the player's race position from the bottom-right HUD.

Pipeline:
  1. Collect crops:  python demo_try/collect_ranks.py --video race.mov --crop ...
  2. Sort crops into demo_try/rank_templates/<1-12>/*.jpg
  3. Match live:     RankDetector().predict(frame_bgr_1920x1080)

Assumes a rectified fullscreen frame 1920x1080 (same as items / D3).
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

# Bottom-right place indicator (1st / 2nd / ...) on 1920x1080 MK8DX
RANK_BOX = (1550, 840, 1915, 1075)  # x0, y0, x1, y1
TEMPLATES_DIR = Path(__file__).resolve().parent / "rank_templates"
SCALES = (0.85, 0.92, 1.0, 1.08, 1.15)


def crop_rank(frame_bgr: np.ndarray, box=RANK_BOX) -> np.ndarray:
    """Crop the place HUD from a BGR frame (any size: box is scaled from 1920x1080)."""
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = box
    sx, sy = w / 1920.0, h / 1080.0
    x0, x1 = int(x0 * sx), int(x1 * sx)
    y0, y1 = int(y0 * sy), int(y1 * sy)
    return frame_bgr[y0:y1, x0:x1].copy()


def _prepare(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    return cv2.GaussianBlur(clahe.apply(gray), (3, 3), 0)


class RankDetector:
    """Template matching: one folder per place (1, 2, ... 12)."""

    MARGIN = 0.04
    MIN_CROP_STD = 12.0

    def __init__(self, templates_dir: Path = TEMPLATES_DIR, threshold: float = 0.52):
        self.threshold = threshold
        self.templates: dict[str, list[np.ndarray]] = {}
        self.reload(templates_dir)

    def reload(self, templates_dir: Path = TEMPLATES_DIR):
        self.templates = {}
        root = Path(templates_dir)
        if not root.is_dir():
            return
        for folder in sorted(root.iterdir(), key=lambda p: (not p.name.isdigit(), p.name)):
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            imgs = []
            for path in sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png")):
                img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if img is not None and img.size:
                    imgs.append(_prepare(img))
            if imgs:
                self.templates[folder.name] = imgs

    @property
    def ready(self) -> bool:
        return bool(self.templates)

    def predict(self, frame_bgr: np.ndarray) -> dict:
        crop = crop_rank(frame_bgr)
        if crop.size == 0:
            return {"rank": None, "score": 0.0, "crop": crop}
        gray_raw = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if float(gray_raw.std()) < self.MIN_CROP_STD:
            return {"rank": None, "score": 0.0, "crop": crop, "reason": "blank_crop"}
        gray = _prepare(gray_raw)
        if not self.templates:
            return {"rank": None, "score": 0.0, "crop": crop, "reason": "no_templates"}

        pad = 10
        search = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        best_name, best_score, second_score = None, -1.0, -1.0
        for name, refs in self.templates.items():
            class_best = -1.0
            for ref in refs:
                for scale in SCALES:
                    tw = max(8, int(ref.shape[1] * scale))
                    th = max(8, int(ref.shape[0] * scale))
                    if tw >= search.shape[1] or th >= search.shape[0]:
                        continue
                    templ = cv2.resize(ref, (tw, th), interpolation=cv2.INTER_AREA)
                    score = float(cv2.matchTemplate(search, templ, cv2.TM_CCOEFF_NORMED).max())
                    if score > class_best:
                        class_best = score
            if class_best > best_score:
                second_score = best_score
                best_name, best_score = name, class_best
            elif class_best > second_score:
                second_score = class_best
        if best_score < self.threshold or (best_score - second_score) < self.MARGIN:
            return {"rank": None, "score": best_score, "crop": crop}
        return {"rank": best_name, "score": best_score, "crop": crop}


class RankAnnouncer:
    """Speak the current place every 10 seconds, after a short confirm."""

    PHRASES = {
        "1": "You are first",
        "2": "You are second",
        "3": "You are third",
        "4": "You are fourth",
        "5": "You are fifth",
        "6": "You are sixth",
        "7": "You are seventh",
        "8": "You are eighth",
        "9": "You are ninth",
        "10": "You are tenth",
        "11": "You are eleventh",
        "12": "You are twelfth",
    }
    INTERVAL_S = 10.0
    CONFIRM = 3          # place HUD flickers on Continuity; wait a bit more than items
    SOFT_MISS = 6
    HOLD_MISS = 16

    def __init__(self, detector: RankDetector | None = None, clock=None):
        self.detector = detector or RankDetector()
        self.clock = clock or time.monotonic
        self.last_score = 0.0
        self.last_raw = None
        self._candidate = None
        self._confirm = 0
        self._miss = 0
        self._held = None
        self._next_speak_at = 0.0

    def reset(self):
        self.last_score = 0.0
        self.last_raw = None
        self._candidate = None
        self._confirm = 0
        self._miss = 0
        self._held = None
        self._next_speak_at = 0.0

    def update(self, frame_bgr: np.ndarray) -> str | None:
        result = self.detector.predict(frame_bgr)
        rank = result.get("rank")
        self.last_score = float(result.get("score") or 0.0)
        self.last_raw = rank

        if rank is None:
            self._miss += 1
            if self._miss >= self.SOFT_MISS:
                self._candidate = None
                self._confirm = 0
            if self._miss >= self.HOLD_MISS:
                self._held = None
            return None

        self._miss = 0
        if rank == self._candidate:
            self._confirm += 1
        else:
            self._candidate = rank
            self._confirm = 1
        if self._confirm < self.CONFIRM:
            return None

        self._held = rank
        now = float(self.clock())
        if now < self._next_speak_at:
            return None
        self._next_speak_at = now + self.INTERVAL_S
        return self.PHRASES.get(rank, f"You are {rank}")
