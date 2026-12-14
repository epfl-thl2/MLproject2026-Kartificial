"""Lightweight recognition on a sharp, rectified, fullscreen BGR frame."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

UNKNOWN = "UNKNOWN"
Rank = int | Literal["UNKNOWN"]
RANK_BOX = (1550, 840, 1915, 1075)  # in the 1920 × 1080 game frame
SAMPLES = Path(__file__).with_name("samples")
METHODS = ("template", "edge", "hog")
DEFAULT_METHOD = "edge"
SIZE = (110, 70)
# Same HUD coordinates for every sample, with room for scale and translation.
# Each scoring window covers the full number and ends before its suffix.
WINDOWS = ((1, 1, 43), (2, 9, 49), (10, 12, 60))
ANCHOR = (48, 17, 277, 193)  # x0, y0, x1, y1 in the 365 × 235 ROI
SCALES = (0.85, 0.92, 1.0, 1.08, 1.15)
OFFSETS = tuple((x, y) for x in (-2, 0, 2) for y in (-2, 0, 2))
CAPTURE_SHIFTS = ((0, -7), (-3, -7), (-7, -10), (-10, -12), (-13, -13))
SEARCH = (tuple((scale, x, y) for scale in SCALES for x, y in OFFSETS)
          + tuple((scale, x, y) for scale in (0.92, 1.0, 1.08) for x, y in CAPTURE_SHIFTS))


@dataclass(frozen=True)
class Detection:
    rank: Rank
    confidence: float


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Image illisible : {path}")
    return image


def crop_rank(frame: np.ndarray) -> np.ndarray:
    """Return the ranking ROI, scaling its coordinates to the game frame."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = RANK_BOX
    return frame[round(y0 * h / 1080):round(y1 * h / 1080),
                 round(x0 * w / 1920):round(x1 * w / 1920)]


def manifest(root: Path = SAMPLES) -> list[dict[str, str]]:
    with (root / "inventory.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def _gray(roi: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    return cv2.resize(gray, SIZE, interpolation=cv2.INTER_AREA)


def _patch(gray: np.ndarray, scale: float = 1.0, dx: int = 0, dy: int = 0) -> np.ndarray:
    x0, y0, x1, y1 = ANCHOR
    left, top, right, bottom = RANK_BOX
    sx, sy = SIZE[0] / (right - left), SIZE[1] / (bottom - top)
    cx, cy = (x0 + x1) * sx / 2, (y0 + y1) * sy / 2
    width, height = (x1 - x0) * sx, (y1 - y0) * sy
    matrix = np.float32([[scale, 0, cx + dx - scale * width / 2],
                         [0, scale, cy + dy - scale * height / 2]])
    return cv2.warpAffine(gray, matrix, (round(width), round(height)),
                          flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _feature(patch: np.ndarray, method: str) -> np.ndarray:
    values = cv2.GaussianBlur(patch.astype(np.float32), (3, 3), 0.65)
    if method == "edge":
        gx = cv2.Sobel(values, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(values, cv2.CV_32F, 0, 1)
        return cv2.magnitude(gx, gy)
    return values - cv2.GaussianBlur(values, (0, 0), 2.1)


def _mask(shape: tuple[int, ...], last_x: int, *, hog: bool = False) -> np.ndarray:
    # Keep the far-left context so a fragment of 10–12 cannot be aligned as 1.
    # Trim the top-right where the superscript starts on the French HUD.
    mask = np.zeros(shape, dtype=bool)
    mask[2:-3, 2:min(last_x, shape[1] - 1)] = True
    if hog:
        mask[2:19, 54:] = False
    return mask


def _unit(rows: np.ndarray) -> np.ndarray:
    centered = rows - rows.mean(axis=1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-6)


class RankRecognizer:
    """Predict ranks 1–12 or UNKNOWN. Confidence is a score in [0, 1]."""

    def __init__(self, references, *, method=DEFAULT_METHOD, threshold=None, margin=None):
        if method not in METHODS:
            raise ValueError(f"Méthode inconnue : {method}")
        default_threshold, default_margin = {"template": (0.51, 0.08),
                                             "edge": (0.51, 0.08),
                                             "hog": (0.54, 0.08)}[method]
        self.method = method
        self.threshold = default_threshold if threshold is None else threshold
        self.margin = default_margin if margin is None else margin
        if not (0 <= self.threshold <= 1 and 0 < self.margin <= 1):
            raise ValueError("Seuil dans [0, 1] et marge dans ]0, 1] requis.")
        self.banks = []
        self.labels = np.arange(1, 13)
        prepared = [(label, _gray(roi)) for label, roi in references]
        if {label for label, _ in prepared} != set(self.labels):
            raise ValueError("Une référence par classement de 1 à 12 est requise.")
        if method == "hog":
            self._train_hog(prepared)
            return
        patches = np.stack([_feature(_patch(gray), method) for _, gray in prepared])
        labels = np.array([label for label, _ in prepared])
        for first, last, end in WINDOWS:
            keep = (first <= labels) & (labels <= last)
            mask = _mask(patches.shape[1:], end)
            bank = _unit(patches[keep][:, mask]).T.copy()
            self.banks.append((mask, labels[keep], bank))

    @classmethod
    def load(cls, root: Path = SAMPLES, **kwargs) -> RankRecognizer:
        root = Path(root)
        rows = manifest(root)
        return cls(((int(row["rank"]), read_image(root / row["path"]))
                    for row in rows if row["split"] == "train"), **kwargs)

    def predict(self, frame: np.ndarray) -> Detection:
        return self.predict_roi(crop_rank(frame))

    def predict_roi(self, roi: np.ndarray) -> Detection:
        if roi.size == 0:
            return Detection(UNKNOWN, 0.0)
        gray = _gray(roi)
        if float(_patch(gray).std()) < 6:
            return Detection(UNKNOWN, 0.0)
        if self.method == "hog":
            scores = self._hog_scores(gray)
        else:
            patches = np.stack([_feature(_patch(gray, *variant), self.method)
                                for variant in SEARCH])
            scores = np.full(12, -1.0)
            for mask, labels, bank in self.banks:
                # Centered, unit-norm dot product == TM_CCOEFF_NORMED.
                reference_scores = cv2.gemm(_unit(patches[:, mask]), bank, 1, None, 0).max(axis=0)
                np.maximum.at(scores, labels - 1, reference_scores)
        runner_up, best = scores.argsort()[-2:]
        confidence = float(np.clip(scores[best], 0, 1))
        accepted = confidence >= self.threshold and scores[best] - scores[runner_up] >= self.margin
        return Detection(int(self.labels[best]) if accepted else UNKNOWN, confidence)

    def _hog(self, patch: np.ndarray) -> np.ndarray:
        patch = patch.copy()
        patch[~_mask(patch.shape, patch.shape[1], hog=True)] = np.median(patch)
        return self.hog.compute(cv2.resize(patch, (64, 48))).ravel()

    def _train_hog(self, prepared):
        self.hog = cv2.HOGDescriptor((64, 48), (16, 16), (8, 8), (8, 8), 9)
        variants = ((1.0, 0, 0), (0.94, -3, 0), (1.06, 3, 0), (1.0, 0, -3), (1.0, 0, 3))
        train = np.stack([self._hog(_patch(gray, *variant))
                          for _, gray in prepared for variant in variants])
        labels = np.repeat([rank for rank, _ in prepared], len(variants))
        self.svms = []
        for label in self.labels:
            svm = cv2.ml.SVM_create()
            svm.setKernel(cv2.ml.SVM_LINEAR)
            svm.setType(cv2.ml.SVM_C_SVC)
            weight = (labels != label).sum() / (labels == label).sum()
            svm.setClassWeights(np.float32([1, weight]))
            svm.train(train, cv2.ml.ROW_SAMPLE, np.where(labels == label, 1, -1).astype(np.int32))
            self.svms.append(svm)

    def _hog_scores(self, gray: np.ndarray) -> np.ndarray:
        features = np.stack([self._hog(_patch(gray, scale)) for scale in SCALES])
        # OpenCV's binary raw margin is positive on the -1 side in this encoding.
        margins = np.array([-svm.predict(features, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1].min()
                            for svm in self.svms])
        return 0.5 + 0.5 * margins / (1 + np.abs(margins))
