"""Detect the current Mario Kart item from the top-left HUD circle.

Pipeline (start here for Round 2 HUD cues):
  1. Collect crops:  python demo_try/collect_items.py --video race.mp4 ...
  2. Sort crops into demo_try/item_templates/<name>/*.jpg
  3. Match live:     ItemDetector().predict(frame_bgr_1920x1080)

Assumes a rectified fullscreen frame 1920x1080 (same as screen_rectify / D3 fullscreen).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Top-left item roulette on 1920x1080 fullscreen (tight on the circle)
ITEM_BOX = (67, 49, 267, 249)  # x0, y0, x1, y1  (retuned on 2026-12-14 HUD photo)
# Continuity Camera HUD sits lower and farther right than the Mac fullscreen circle.
CONT_ITEM_BOX = (0, 30, 360, 340)
ITEM_BOXES = (ITEM_BOX, CONT_ITEM_BOX)
TEMPLATES_DIR = Path(__file__).resolve().parent / "item_templates"
SCALES = (1.0,)


def crop_item(frame_bgr: np.ndarray, box=ITEM_BOX) -> np.ndarray:
    """Crop the item circle from a BGR frame (any size: box is scaled from 1920x1080)."""
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = box
    sx, sy = w / 1920.0, h / 1080.0
    x0, x1 = int(x0 * sx), int(x1 * sx)
    y0, y1 = int(y0 * sy), int(y1 * sy)
    return frame_bgr[y0:y1, x0:x1].copy()


def _prepare(gray: np.ndarray) -> np.ndarray:
    # Continuity / filmed-monitor: flatten lighting before blur
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    return cv2.GaussianBlur(clahe.apply(gray), (3, 3), 0)


class ItemDetector:
    """Template matching over folders of example crops (one folder per item name)."""

    # Coin is the noisiest false-positive on Continuity — keep it strict
    CLASS_THRESHOLD = {
        "coin": 0.72,
        "banana": 0.50,
        "double_banana": 0.50,
        "triple_banana": 0.50,
        "green_shell": 0.50,
        "blue_shell": 0.64,
        "boo": 0.75,
    }
    MARGIN = 0.05  # best must beat 2nd-best class by this much
    MIN_CROP_STD = 14.0  # reject blank wall / flat crops (not an item slot)

    def __init__(self, templates_dir: Path = TEMPLATES_DIR, threshold: float = 0.50):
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
        for folder in sorted(root.iterdir()):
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
        """Return {item, score, empty}. item is None if below threshold or no templates."""
        mac = self._predict_crop(crop_item(frame_bgr, ITEM_BOX))
        if mac.get("item"):
            return mac
        cont = self._predict_crop(crop_item(frame_bgr, CONT_ITEM_BOX))
        if cont.get("item"):
            return cont
        usable = [row for row in (mac, cont) if not row.get("empty")]
        if usable:
            return max(usable, key=lambda row: row.get("score") or 0.0)
        return mac

    def _predict_crop(self, crop: np.ndarray) -> dict:
        if crop.size == 0:
            return {"item": None, "score": 0.0, "empty": True, "crop": crop}
        gray_raw = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Empty wall / bad calibration → flat crop that still "matches" coin templates
        if float(gray_raw.std()) < self.MIN_CROP_STD:
            return {"item": None, "score": 0.0, "empty": True, "crop": crop, "reason": "blank_crop"}
        gray = _prepare(gray_raw)
        if not self.templates:
            return {"item": None, "score": 0.0, "empty": False, "crop": crop, "reason": "no_templates"}

        # Templates are often the same size as ITEM_BOX; matchTemplate needs a
        # strictly larger search image, so pad a few pixels.
        pad = 10
        search = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

        best_name, best_score = None, -1.0
        second_score = -1.0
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
        need = self.CLASS_THRESHOLD.get(best_name, self.threshold) if best_name else self.threshold
        if best_score < need or (best_score - second_score) < self.MARGIN:
            return {"item": None, "score": best_score, "empty": False, "crop": crop}
        return {"item": best_name, "score": best_score, "empty": False, "crop": crop}


class ItemAnnouncer:
    """Speak once when a *new* item family is acquired — not on every HUD flicker.

    Rules:
      - Triple bananas → throw 2 → HUD shows 1 banana: stay silent (same family).
      - Brief detection drops (None) do not re-trigger the same item.
      - Only a different family (or empty long enough, then a new pickup) speaks.
    """

    PHRASES = {
        "banana": "You got a banana.",
        "triple_banana": "You got triple bananas.",
        "green_shell": "You got a green shell.",
        "triple_green_shell": "You got three green shells.",
        "red_shell": "You got a red shell.",
        "triple_red_shell": "You got three red shells.",
        "mushroom": "You got a mushroom.",
        "triple_mushroom": "You got triple mushrooms.",
        "golden_mushroom": "You got a golden mushroom.",
        "bobomb": "You got a Bob-omb.",
        "blooper": "You got a Blooper.",
        "lightning": "You got lightning.",
        "fire_flower": "You got a fire flower.",
        "boomerang": "You got a boomerang.",
        "piranha_plant": "You got a piranha plant.",
        "eight": "You got the crazy eight.",
        "crazy_eight": "You got the crazy eight.",
        "boo": "You got a Boo.",
        "coin": "You got a coin.",
        "star": "Star! You're invincible!",
        "bullet": "Bullet Bill! Sit back and fly!",
        "blue_shell": "Blue shell! Take out the leader!",
        "horn": "Super horn! Blast that blue shell!",
        "super_horn": "Super horn! Blast that blue shell!",
        "empty": "No item",
    }
    # Remaining stack after one banana or mushroom is used: stay silent.
    SILENT = {"double_banana", "double_mushroom", "empty"}
    VOICE_IDS = {
        "eight": "item_crazy_eight",
        "crazy_eight": "item_crazy_eight",
        "horn": "item_super_horn",
        "super_horn": "item_super_horn",
    }

    # (family_id, stack_rank) — depleting a stack keeps the same family_id
    FAMILY = {
        "banana": ("banana", 1),
        "double_banana": ("banana", 2),
        "triple_banana": ("banana", 3),
        "mushroom": ("mushroom", 1),
        "double_mushroom": ("mushroom", 2),
        "triple_mushroom": ("mushroom", 3),
        "green_shell": ("green_shell", 1),
        "triple_green_shell": ("green_shell", 3),
        "red_shell": ("red_shell", 1),
        "triple_red_shell": ("red_shell", 3),
        "coin": ("coin", 1),
        "horn": ("horn", 1),
        "super_horn": ("horn", 1),
        "piranha_plant": ("piranha_plant", 1),
        "crazy_eight": ("eight", 1),
        "bobomb": ("bobomb", 1),
        "blooper": ("blooper", 1),
        "boo": ("boo", 1),
        "star": ("star", 1),
        "bullet": ("bullet", 1),
        "lightning": ("lightning", 1),
        "blue_shell": ("blue_shell", 1),
        "golden_mushroom": ("golden_mushroom", 1),
        "fire_flower": ("fire_flower", 1),
        "boomerang": ("boomerang", 1),
        "eight": ("eight", 1),
        "empty": ("empty", 0),
    }

    CONFIRM = 2          # need two hits (with soft gaps) before speaking
    SOFT_MISS = 5
    HOLD_MISS = 8        # ~1 s empty (item roulette) before allowing another pickup

    def __init__(self, detector: ItemDetector | None = None):
        self.detector = detector or ItemDetector()
        self.last_score = 0.0
        self.last_raw = None       # raw detector label this frame
        self._candidate = None
        self._confirm = 0
        self._miss = 0
        self._held = None          # last stable item name
        self._announced_family = None
        self.last_voice_id = None

    def reset(self):
        self.last_score = 0.0
        self.last_raw = None
        self._candidate = None
        self._confirm = 0
        self._miss = 0
        self._held = None
        self._announced_family = None
        self.last_voice_id = None

    @classmethod
    def voice_id(cls, item: str) -> str:
        return cls.VOICE_IDS.get(item, f"item_{item}")

    @classmethod
    def _family(cls, item: str | None) -> tuple[str, int] | None:
        if not item:
            return None
        return cls.FAMILY.get(item, (item, 1))

    def update(self, frame_bgr: np.ndarray) -> str | None:
        """Return a phrase only when a new item family is acquired."""
        result = self.detector.predict(frame_bgr)
        item = result.get("item")
        self.last_score = float(result.get("score") or 0.0)
        self.last_raw = item

        if item is None or item == "empty":
            self._miss += 1
            # Do NOT wipe the candidate on the first miss — coin flickers a lot.
            if self._miss >= self.SOFT_MISS:
                self._candidate = None
                self._confirm = 0
            if self._miss >= self.HOLD_MISS:
                self._held = None
                self._announced_family = None
            return None

        self._miss = 0
        cand_fam = self._family(self._candidate)
        item_fam = self._family(item)
        # Same family counts even if stack rank changes (triple↔double) or coin↔coin
        if self._candidate is not None and cand_fam and item_fam and cand_fam[0] == item_fam[0]:
            self._confirm += 1
            # Prefer the higher stack rank as the locked label (triple > double > single)
            if item_fam[1] >= cand_fam[1]:
                self._candidate = item
        else:
            self._candidate = item
            self._confirm = 1

        if self._confirm < self.CONFIRM:
            return None

        # Stable readout locked
        item = self._candidate
        self._held = item
        fam = self._family(item)
        if fam is None:
            return None
        family_id, _rank = fam

        # Same family (e.g. triple → double → single banana while throwing): silent
        if family_id == self._announced_family:
            return None

        # New family acquired → speak once. Continuity frames often keep a weak
        # false label after the item is used, so waiting for a fully empty HUD
        # would hide the next real item.
        self._announced_family = family_id
        if item in self.SILENT:
            self.last_voice_id = None
            return None
        self.last_voice_id = self.voice_id(item)
        return self.PHRASES.get(item, item.replace("_", " ").title())
