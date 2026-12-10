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

# Top-left item roulette on 1920x1080 MK8DX fullscreen (tight on the circle)
ITEM_BOX = (160, 104, 336, 280)  # x0, y0, x1, y1  (tuned on vs screen recording @ 1920x1080)
TEMPLATES_DIR = Path(__file__).resolve().parent / "item_templates"
SCALES = (0.85, 0.92, 1.0, 1.08, 1.15)


def crop_item(frame_bgr: np.ndarray, box=ITEM_BOX) -> np.ndarray:
    """Crop the item circle from a BGR frame (any size: box is scaled from 1920x1080)."""
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = box
    sx, sy = w / 1920.0, h / 1080.0
    x0, x1 = int(x0 * sx), int(x1 * sx)
    y0, y1 = int(y0 * sy), int(y1 * sy)
    return frame_bgr[y0:y1, x0:x1].copy()


def _prepare(gray: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(gray, (3, 3), 0)


class ItemDetector:
    """Template matching over folders of example crops (one folder per item name)."""

    def __init__(self, templates_dir: Path = TEMPLATES_DIR, threshold: float = 0.72):
        self.threshold = threshold
        self.templates: dict[str, list[np.ndarray]] = {}
        self.reload(templates_dir)

    def reload(self, templates_dir: Path = TEMPLATES_DIR):
        self.templates = {}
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

    @property
    def ready(self) -> bool:
        return bool(self.templates)

    def predict(self, frame_bgr: np.ndarray) -> dict:
        """Return {item, score, empty}. item is None if below threshold or no templates."""
        crop = crop_item(frame_bgr)
        if crop.size == 0:
            return {"item": None, "score": 0.0, "empty": True, "crop": crop}
        gray = _prepare(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        if not self.templates:
            return {"item": None, "score": 0.0, "empty": False, "crop": crop, "reason": "no_templates"}

        best_name, best_score = None, -1.0
        for name, refs in self.templates.items():
            for ref in refs:
                for scale in SCALES:
                    tw = max(8, int(ref.shape[1] * scale))
                    th = max(8, int(ref.shape[0] * scale))
                    if tw >= gray.shape[1] or th >= gray.shape[0]:
                        continue
                    templ = cv2.resize(ref, (tw, th), interpolation=cv2.INTER_AREA)
                    score = float(cv2.matchTemplate(gray, templ, cv2.TM_CCOEFF_NORMED).max())
                    if score > best_score:
                        best_name, best_score = name, score
        if best_score < self.threshold:
            return {"item": None, "score": best_score, "empty": False, "crop": crop}
        return {"item": best_name, "score": best_score, "empty": False, "crop": crop}


class ItemAnnouncer:
    """Speak only when the recognized item *changes* (never spam)."""

    PHRASES = {
        "banana": "Banana",
        "double_banana": "Double bananas",
        "triple_banana": "Triple bananas",
        "green_shell": "Green shell",
        "red_shell": "Red shell",
        "mushroom": "Mushroom",
        "double_mushroom": "Double mushrooms",
        "triple_mushroom": "Triple mushrooms",
        "bobomb": "Bobomb",
        "coin": "Coin",
        "blooper": "Blooper",
        "star": "Star",
        "bullet": "Bullet bill",
        "lightning": "Lightning",
        "golden_mushroom": "Golden mushrooms",
        "fire_flower": "Fire flower",
        "boomerang": "Boomerang",
        "horn": "Horn",
        "eight": "Crazy eight",
        "empty": "No item",
    }

    def __init__(self, detector: ItemDetector | None = None):
        self.detector = detector or ItemDetector()
        self.last_item = object()  # sentinel: force first change after reset

    def reset(self):
        self.last_item = object()

    def update(self, frame_bgr: np.ndarray) -> str | None:
        """If item changed, return a short English phrase; else None."""
        result = self.detector.predict(frame_bgr)
        item = result.get("item")
        if item == self.last_item:
            return None
        self.last_item = item
        if item is None:
            return None  # unknown / spinning roulette: stay quiet
        return self.PHRASES.get(item, item.replace("_", " ").title())
