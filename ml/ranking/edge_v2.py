"""Full-number template matching with locally normalized, oriented edges."""

from pathlib import Path

import cv2
import numpy as np

from .core import SAMPLES, UNKNOWN, Detection, crop_rank, manifest, read_image
from .color import digit_color

# At 100 × 64, take a digit window anchored in the 365 × 235 P3 crop.
ROI_SIZE = (100, 64)
PATCH_SIZE = (27, 22)
SAMPLE_STEP = 2  # oriented fields are smoothed before taking every other pixel
ANCHOR = (42.5, 27.5)
SCALES = (0.80, 0.88, 0.96, 1.04, 1.12, 1.20)
SHIFTS = ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2),
          (-2, -2), (2, -2), (-2, 2), (2, 2))
CAPTURE_SHIFTS = ((0, -7), (-3, -7), (-6, -9), (-9, -11), (-12, -12), (-15, -12))
SEARCH = (tuple((s, x, y) for s in SCALES for x, y in SHIFTS)
          + tuple((s, x, y) for s in (0.88, 1.0, 1.12) for x, y in CAPTURE_SHIFTS))
COLOR_SEARCH = ((1.0, 0, 0), (0.88, 0, 0), (1.12, 0, 0),
                (1.0, 0, -7), (1.0, -6, -9), (1.0, -12, -12))
V2_SIGNALS = {"edge-v2-shape": "shape", "edge-v2-color": "color", "edge-v2": "hybrid"}


def _gray(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    return cv2.resize(gray, ROI_SIZE, interpolation=cv2.INTER_AREA)


def _transform(scale, x, y):
    w, h = PATCH_SIZE
    step = scale * SAMPLE_STEP
    return np.float32([[step, 0, ANCHOR[0] + x - step * (w - 1) / 2],
                       [0, step, ANCHOR[1] + y - step * (h - 1) / 2]])


def _orientations(gray):
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.75)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=0.125)
    strength = cv2.magnitude(gx, gy)
    local_energy = cv2.GaussianBlur(strength * strength, (0, 0), 4)
    amplitude = np.minimum(strength / np.sqrt(local_energy + 16), 2.5)
    direction = amplitude / (strength * strength + 1e-6)
    # Double the angle: swapping light and dark leaves the orientation unchanged.
    fields = np.stack((amplitude, 0.8 * direction * (gx * gx - gy * gy),
                       1.6 * direction * gx * gy), axis=-1)
    return cv2.GaussianBlur(fields, (0, 0), 0.85)


def _extract(fields, transform):
    return cv2.warpAffine(fields, transform, PATCH_SIZE,
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _digit_mask(first, last):
    """Keep the expected digit extent and omit the small region to its right."""
    x, y = np.meshgrid(np.arange(PATCH_SIZE[0]) * SAMPLE_STEP + 0.5,
                       np.arange(PATCH_SIZE[1]) * SAMPLE_STEP + 0.5)
    right = 34 if first == 1 else 40 if last == 9 else 50
    except_suffix = (y < 14) & (x >= right - 3)
    return (x >= 3) & (x < right) & (y >= 2) & (y < 43) & ~except_suffix


def _unit(patches, mask):
    selected = patches[:, mask].copy()
    selected[:, :, 0] -= selected[:, :, 0].mean(axis=1, keepdims=True)
    rows = selected.reshape(len(selected), -1)
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-6)


class EdgeRankRecognizer:
    """Detect rank 1–12 from multiple contour references per class."""

    def __init__(self, references, *, signal="hybrid", threshold=None, margin=None):
        if signal not in ("shape", "color", "hybrid"):
            raise ValueError(f"Signal inconnu : {signal}")
        if threshold is None:
            threshold = 0.70 if signal == "color" else 0.50
        if margin is None:
            margin = 0.04 if signal == "color" else 0.06
        if not (0 <= threshold <= 1 and 0 < margin <= 1):
            raise ValueError("Seuil dans [0, 1] et marge dans ]0, 1] requis.")
        self.signal, self.threshold, self.margin = signal, threshold, margin
        references = list(references)
        labels = np.asarray([label for label, _ in references])
        if set(labels) != set(range(1, 13)):
            raise ValueError("Une référence par classement de 1 à 12 est requise.")
        transform = _transform(1, 0, 0)
        if signal != "shape":
            color_refs = [(label, digit_color(_extract(self._color_roi(image), transform)))
                          for label, image in references]
            self.color_bank = {}
            for rank in set(labels):
                valid = [color for label, color in color_refs if label == rank and color is not None]
                if valid:
                    self.color_bank[rank] = np.stack(valid)
            self.color_transforms = tuple(_transform(*variant) for variant in COLOR_SEARCH)
        if signal == "color":
            return
        patches = np.stack([_extract(_orientations(_gray(image)), transform) for _, image in references])
        self.banks = []
        for first, last in ((1, 1), (2, 9), (10, 12)):
            keep = (first <= labels) & (labels <= last)
            mask = _digit_mask(first, last)
            self.banks.append((mask, labels[keep], _unit(patches[keep], mask).T.copy()))
        self.transforms = tuple(_transform(*variant) for variant in SEARCH)

    @classmethod
    def load(cls, root=SAMPLES, **kwargs):
        root = Path(root)
        return cls([(int(row["rank"]), read_image(root / row["path"]))
                    for row in manifest(root) if row["split"] == "train"], **kwargs)

    def predict(self, frame):
        return self.predict_roi(crop_rank(frame))

    @staticmethod
    def _color_roi(roi):
        image = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR) if roi.ndim == 2 else roi
        return cv2.resize(image, ROI_SIZE, interpolation=cv2.INTER_AREA)

    def _shape(self, roi):
        scores = np.zeros(12)
        poses = np.zeros(12, dtype=int)
        if roi.size == 0:
            return scores, poses
        gray = _gray(roi)
        if float(gray.std()) < 5:
            return scores, poses
        fields = _orientations(gray)
        patches = np.stack([_extract(fields, matrix) for matrix in self.transforms])
        for mask, labels, bank in self.banks:
            matrix = cv2.gemm(_unit(patches, mask), bank, 1, None, 0)
            best_pose = matrix.argmax(axis=0)
            for column, label in enumerate(labels):
                pose = best_pose[column]
                if matrix[pose, column] > scores[label - 1]:
                    scores[label - 1], poses[label - 1] = matrix[pose, column], pose
        return scores, poses

    def _color_only(self, roi):
        scores = np.zeros(12)
        if roi.size == 0:
            return scores
        color = self._color_roi(roi)
        for transform in self.color_transforms:
            descriptor = digit_color(_extract(color, transform))
            if descriptor is not None:
                for rank, refs in self.color_bank.items():
                    scores[rank - 1] = max(scores[rank - 1], (refs @ descriptor).max())
        return scores

    def scores(self, roi):
        if self.signal == "color":
            return self._color_only(roi)
        shape, poses = self._shape(roi)
        if self.signal == "shape":
            return shape
        contenders = np.flatnonzero((shape >= self.threshold - 0.08) & (shape.max() - shape <= 0.10))
        if len(contenders) < 2:
            return shape
        color_roi = self._color_roi(roi)
        color_scores = {}
        for index in contenders:
            refs = self.color_bank.get(index + 1)
            descriptor = digit_color(_extract(color_roi, self.transforms[poses[index]]))
            if refs is not None and descriptor is not None:
                color_scores[index] = float((refs @ descriptor).max())
        if len(color_scores) != len(contenders):
            return shape
        ranked = sorted(color_scores, key=color_scores.get, reverse=True)
        best, runner_up = ranked[:2]
        color_gap = color_scores[best] - color_scores[runner_up]
        if (shape[best] >= self.threshold - 0.045 and color_scores[best] >= 0.78
                and color_gap >= 0.08):
            # A strong palette contrast may rescue a near-threshold contour.
            # Keep the correction small and local to the ambiguous candidates.
            shape[best] += min(0.05, 0.25 * color_gap)
            for index in ranked[1:]:
                shape[index] -= min(0.04, 0.10 * (color_scores[best] - color_scores[index]))
        return shape

    def predict_roi(self, roi):
        scores = self.scores(roi)
        runner_up, best = scores.argsort()[-2:]
        confidence = float(np.clip(scores[best], 0, 1))
        accepted = confidence >= self.threshold and scores[best] - scores[runner_up] >= self.margin
        return Detection(int(best + 1) if accepted else UNKNOWN, confidence)
