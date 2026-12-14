"""Announce the player's race position.

Live place detection uses the Ranking Sensor V3 in ml.ranking.
This module only decides when and which place phrase to speak.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import cv2
import numpy as np

# Bottom-right place indicator (1st / 2nd / ...) on 1920x1080 MK8DX
RANK_BOX = (1550, 840, 1915, 1075)  # x0, y0, x1, y1
TEMPLATES_DIR = Path(__file__).resolve().parent / "rank_templates"
SCALES = (1.0,)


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
        self._scaled: dict[str, list[list[np.ndarray]]] = {}
        self.reload(templates_dir)

    def reload(self, templates_dir: Path = TEMPLATES_DIR):
        self.templates = {}
        self._scaled = {}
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
                self._scaled[folder.name] = [
                    [
                        cv2.resize(
                            ref,
                            (max(8, int(ref.shape[1] * scale)), max(8, int(ref.shape[0] * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                        for scale in SCALES
                    ]
                    for ref in imgs
                ]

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
        for name, refs in self._scaled.items():
            class_best = -1.0
            for variants in refs:
                for templ in variants:
                    if templ.shape[1] >= search.shape[1] or templ.shape[0] >= search.shape[0]:
                        continue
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
    """Speak the current place every 20 to 30 seconds."""

    PHRASES = {
        "1": "You're in first place.",
        "2": "You're in second place.",
        "3": "You're in third place.",
        "4": "You're in fourth place.",
        "5": "You're in fifth place.",
        "6": "You're in sixth place.",
        "7": "You're in seventh place.",
        "8": "You're in eighth place.",
        "9": "You're in ninth place.",
        "10": "You're in tenth place.",
        "11": "You're in eleventh place.",
        "12": "You're in twelfth place.",
    }
    SPECIALS = {
        "1": ("rank_1_special", "First place! You're the king!"),
        "2": ("rank_2_special", "Second! Push, push, push!"),
        "12": ("rank_12_special", "Last place! Fight back!"),
    }
    SIUU = ("rank_7_siuu", "You're seventh… SIUUUU!")
    INTERVAL_MIN_S = 20.0
    INTERVAL_MAX_S = 30.0
    SPECIAL_CHANCE = 1.0 / 3.0

    def __init__(self, sensor=None, clock=None, rng=None):
        self.sensor = sensor
        self.clock = clock or time.time
        self.rng = rng or random.Random()
        self.last_score = 0.0
        self.last_raw = None
        self.last_voice_id = None
        self._held = None
        self._next_speak_at = 0.0
        self._siuu_played = False

    def reset(self):
        self.last_score = 0.0
        self.last_raw = None
        self.last_voice_id = None
        self._held = None
        self._next_speak_at = 0.0
        self._siuu_played = False
        if self.sensor is not None:
            self.sensor.reset()

    def _cue(self, rank: str) -> tuple[str, str]:
        if rank == "7" and not self._siuu_played:
            self._siuu_played = True
            return self.SIUU
        special = self.SPECIALS.get(rank)
        if special and self.rng.random() < self.SPECIAL_CHANCE:
            return special
        return f"rank_{rank}", self.PHRASES.get(rank, f"You're in place {rank}.")

    def update(self, frame_bgr: np.ndarray, captured_at: float | None = None) -> str | None:
        if self.sensor is None:
            return None
        stamp = float(self.clock() if captured_at is None else captured_at)
        self.sensor.update(frame_bgr, stamp)
        current = self.sensor.snapshot().current
        rank = str(current.rank) if current is not None else None
        self.last_score = float(current.confidence) if current is not None else 0.0
        self.last_raw = rank
        if rank is None:
            return None

        self._held = rank
        now = float(self.clock())
        if now < self._next_speak_at:
            return None
        voice_id, phrase = self._cue(rank)
        self.last_voice_id = voice_id
        self._next_speak_at = now + self.rng.uniform(self.INTERVAL_MIN_S, self.INTERVAL_MAX_S)
        return phrase
