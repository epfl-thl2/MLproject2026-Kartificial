"""Detect the current Mario Kart item from the top-left HUD circle.

Pipeline (start here for Round 2 HUD cues):
  1. Collect crops:  python demo_try/collect_items.py --video race.mp4 ...
  2. Sort crops into demo_try/item_templates/<name>/*.jpg
  3. Match live:     ItemDetector().predict(frame_bgr_1920x1080)

Assumes a rectified fullscreen frame 1920x1080 (same as screen_rectify / D3 fullscreen).
"""
from __future__ import annotations

import time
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
_ANGLES = np.linspace(0, 2 * np.pi, 48, endpoint=False)
_UNIT_X, _UNIT_Y = np.cos(_ANGLES), np.sin(_ANGLES)
_DY, _DX = np.ogrid[-15.5:16.5, -15.5:16.5]
_ICON_MASK = _DX**2 + _DY**2 <= 13**2
_BANANAS = {"banana", "double_banana", "triple_banana"}
_MUSHROOMS = {"mushroom", "double_mushroom", "triple_mushroom"}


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


def _hud_disk(gray: np.ndarray, box) -> tuple[float, float, float] | None:
    """Find a circular rim backed by a dark interior, in the primary slot."""
    x0, y0, x1, y1 = box
    small = cv2.resize(gray, ((x1 - x0) // 4, (y1 - y0) // 4),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    circles = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, 1, 16, param1=55,
                               param2=19, minRadius=15, maxRadius=30)
    if circles is None:
        return None

    h, w = small.shape
    best = None
    best_score = 0.0
    for x, y, radius in circles[0]:
        # Reject the smaller secondary slot and circles cut by the image/crop.
        if x - .90 * radius < 0 or y - .90 * radius < 0:
            continue
        if x + .90 * radius >= w or y + .90 * radius >= h:
            continue
        if not (120 <= x * 4 + x0 <= 290 and 105 <= y * 4 + y0 <= 220):
            continue

        def sample(factor):
            xs = np.rint(x + factor * radius * _UNIT_X).astype(int).clip(0, w - 1)
            ys = np.rint(y + factor * radius * _UNIT_Y).astype(int).clip(0, h - 1)
            return small[ys, xs].astype(float)

        interior = np.minimum(sample(.78), sample(.85))
        rim = np.maximum(sample(.94), sample(1.02))
        dark = interior < 115
        backed_rim = dark & (rim - interior > 9)
        coverage = float(backed_rim.mean())
        if dark.mean() >= .24 and coverage >= .16 and coverage > best_score:
            best_score = coverage
            best = (float(x / w * gray.shape[1]), float(y / h * gray.shape[0]),
                    float(radius / w * gray.shape[1]))
    return best


def _icon_patch(crop: np.ndarray, disk) -> np.ndarray:
    x, y, radius = disk
    half = .90 * radius
    transform = np.float32([[2 * half / 32, 0, x - half],
                            [0, 2 * half / 32, y - half]])
    return cv2.warpAffine(crop, transform, (32, 32),
                          flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _conflicting_colors(patch: np.ndarray) -> set[str]:
    """Veto strong opposite colors; leave low-saturation footage to geometry."""
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    saturated = (s >= 95) & (v >= 80) & _ICON_MASK
    red = np.count_nonzero(saturated & ((h <= 11) | (h >= 170)))
    yellow = np.count_nonzero(saturated & (h >= 19) & (h <= 39))
    minimum = .08 * np.count_nonzero(_ICON_MASK)
    if red >= minimum and red > 2 * yellow:
        return _BANANAS
    if yellow >= minimum and yellow > 2 * red:
        return _MUSHROOMS
    return set()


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
        mac = self._predict_crop(crop_item(frame_bgr, ITEM_BOX), ITEM_BOX)
        if mac.get("item"):
            return mac
        cont = self._predict_crop(crop_item(frame_bgr, CONT_ITEM_BOX), CONT_ITEM_BOX)
        if cont.get("item"):
            return cont
        usable = [row for row in (mac, cont) if not row.get("empty")]
        if usable:
            return max(usable, key=lambda row: row.get("score") or 0.0)
        return mac

    def _predict_crop(self, crop: np.ndarray, box) -> dict:
        if crop.size == 0:
            return {"item": None, "score": 0.0, "empty": True, "crop": crop}
        gray_raw = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Empty wall / bad calibration → flat crop that still "matches" coin templates
        if float(gray_raw.std()) < self.MIN_CROP_STD:
            return {"item": None, "score": 0.0, "empty": True, "crop": crop, "reason": "blank_crop"}
        disk = _hud_disk(gray_raw, box)
        if disk is None:
            return {"item": None, "score": 0.0, "empty": True, "crop": crop, "reason": "no_disk"}
        patch = _icon_patch(crop, disk)
        # A visible rim alone is not an item. Reject near-uniform interiors
        # before matching so the rim itself cannot vote for an icon.
        center = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)[_ICON_MASK]
        if float(center.std()) < 11.0:
            return {"item": None, "score": 0.0, "empty": True, "crop": crop,
                    "reason": "empty_disk"}
        excluded = _conflicting_colors(patch)
        signature = cv2.GaussianBlur(patch, (5, 5), 0)[_ICON_MASK]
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
            if name in excluded:
                continue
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
        return {"item": best_name, "score": best_score, "empty": False, "crop": crop,
                "signature": signature}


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

    CONFIRM_FRAMES = 3
    STABLE_S = .24
    COIN_STABLE_S = .36
    MAX_FRAME_GAP_S = .55
    EMPTY_S = 1.8        # the held icon can flash out repeatedly during item use
    MAX_ICON_DELTA = 30.0

    def __init__(self, detector: ItemDetector | None = None):
        self.detector = detector or ItemDetector()
        self.reset()

    def reset(self):
        self.last_score = 0.0
        self.last_raw = None
        self.last_reason = None
        self.slot_present = False
        self._last_frame_at = None
        self._empty_since = None
        self._clear_candidate()
        self._held = None
        self._announced_family = None
        self.last_voice_id = None

    def _clear_candidate(self):
        self._candidate = None
        self._confirm = 0
        self._candidate_since = None
        self._signature = None

    @classmethod
    def voice_id(cls, item: str) -> str:
        return cls.VOICE_IDS.get(item, f"item_{item}")

    @classmethod
    def _family(cls, item: str | None) -> tuple[str, int] | None:
        if not item:
            return None
        return cls.FAMILY.get(item, (item, 1))

    def update(self, frame_bgr: np.ndarray, captured_at: float | None = None) -> str | None:
        return self.observe(self.detector.predict(frame_bgr), captured_at)

    def pending_is_current(self, voice_id: str | None) -> bool:
        """A delayed cue can play only while its confirmed family is visible."""
        return (self.pending_is_held(voice_id) and self._candidate == self._held
                and self._candidate_is_stable(self._last_frame_at))

    def pending_is_held(self, voice_id: str | None) -> bool:
        return self._held is not None and voice_id == self.voice_id(self._held)

    def _candidate_is_stable(self, stamp: float) -> bool:
        required_s = self.COIN_STABLE_S if self._candidate == "coin" else self.STABLE_S
        return (self._confirm >= self.CONFIRM_FRAMES
                and stamp - self._candidate_since >= required_s)

    def observe(self, result: dict, captured_at: float | None = None) -> str | None:
        """Confirm an acquisition only on consecutive, visually stable frames."""
        stamp = time.monotonic() if captured_at is None else captured_at
        if self._last_frame_at is not None:
            gap = stamp - self._last_frame_at
            if gap <= 0:
                return None
            if gap > self.MAX_FRAME_GAP_S:
                self._clear_candidate()
                self._empty_since = None
        self._last_frame_at = stamp
        item = result.get("item")
        self.last_score = float(result.get("score") or 0.0)
        self.last_raw = item
        self.last_reason = result.get("reason")
        self.slot_present = not result.get("empty", False) and item != "empty"

        if not self.slot_present:
            self._clear_candidate()
            if self._empty_since is None:
                self._empty_since = stamp
            if stamp - self._empty_since >= self.EMPTY_S:
                self._held = None
                self._announced_family = None
            return None
        self._empty_since = None
        if item is None:
            self._clear_candidate()
            return None

        signature = result.get("signature")
        changed = (
            signature is not None and self._signature is not None
            and cv2.norm(signature, self._signature, cv2.NORM_L1) / signature.size > self.MAX_ICON_DELTA
        )
        if self._candidate != item or changed:
            self._candidate = item
            self._candidate_since = stamp
            self._signature = signature
            self._confirm = 0

        self._confirm += 1
        if not self._candidate_is_stable(stamp):
            return None

        # Stable readout locked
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
