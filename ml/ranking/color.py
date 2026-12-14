"""Color descriptors sampled in a digit interior, independent of edge features."""

import cv2
import numpy as np

HUE_BINS = 30


def digit_color(patch):
    """Square-rooted hue/saturation histograms in the upper and lower digit."""
    # The common interior avoids both French superscripts and English baseline suffixes.
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    background = np.median(hsv[3:20, :5, 2])
    pieces = []
    for start, stop in ((3, 11), (11, 20)):
        hue, saturation, value = hsv[start:stop, 7:18].astype(np.float32).reshape(-1, 3).T
        # A bright digit should contribute more than its background. The percentile
        # also works when a bright road makes the surrounding column unreliable.
        floor = max(float(np.percentile(value, 40)), min(background, np.percentile(value, 75)))
        weights = np.maximum(value - floor, 0)
        if weights.sum() < 60:
            return None
        chroma = np.clip((saturation - 18) / 55, 0, 1)
        location = hue * (HUE_BINS / 180)
        bin0 = location.astype(np.int32) % HUE_BINS
        fraction = location - np.floor(location)
        saturated = np.clip((saturation - 55) / 160, 0, 1)
        bands = []
        for membership in (1 - saturated, saturated):
            votes = weights * chroma * membership
            hist = np.bincount(bin0, votes * (1 - fraction), minlength=HUE_BINS)
            hist += np.bincount((bin0 + 1) % HUE_BINS, votes * fraction, minlength=HUE_BINS)
            bands.append((np.roll(hist, -1) + 2 * hist + np.roll(hist, 1)) / 4)
        neutral = np.sum(weights * (1 - chroma))
        pieces.append(np.sqrt(np.concatenate((*bands, [neutral])) / weights.sum()))
    return (np.concatenate(pieces) / np.sqrt(len(pieces))).astype(np.float32)
