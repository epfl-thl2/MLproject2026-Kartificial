"""Exact E04/E05 image transform and historical capture geometry."""

import numpy as np
from PIL import Image
import torch

MASKS = {
    "ghosts": ((185, 160, 330, 225), (155, 220, 360, 314)),
    "nml": ((195, 118, 320, 215), (160, 210, 355, 314)),
}
REFERENCE_SIZE = (1920, 1012)
ROAD_BOX = (330, 120, 1430, 890)
ROAD_SIZE = (448, 314)
MEAN = (.485, .456, .406)
STD = (.229, .224, .225)


def reference_pixels(frame, geometry="auto"):
    import cv2

    frame = frame.convert("RGB")
    ratio = frame.width / frame.height
    near_reference = abs(ratio - 1920 / 1012) < .03
    near_fullscreen = abs(ratio - 16 / 9) < .03
    if geometry == "auto":
        geometry = "reference" if near_reference else "fullscreen"
    pixels = np.asarray(frame)
    if geometry == "reference" and near_reference:
        reference = pixels if frame.size == REFERENCE_SIZE else cv2.resize(pixels, REFERENCE_SIZE)
    elif geometry == "fullscreen" and near_fullscreen:
        game = cv2.resize(pixels, (1800, 1012), interpolation=cv2.INTER_LINEAR)
        reference = cv2.copyMakeBorder(game, 0, 0, 60, 60, cv2.BORDER_CONSTANT, value=0)
    else:
        raise ValueError("Incompatible frame aspect ratio. Crop the gameplay rectangle first.")
    return reference


def road_crop(frame, geometry="auto"):
    import cv2

    reference = reference_pixels(frame, geometry)
    x0, y0, x1, y1 = ROAD_BOX
    return Image.fromarray(cv2.resize(reference[y0:y1, x0:x1], ROAD_SIZE, interpolation=cv2.INTER_LINEAR))


def preprocess_crop(image, *, source):
    if source not in MASKS:
        raise ValueError("Choose the historical mask: ghosts or nml")
    crop = image.convert("RGB")
    sx, sy = crop.width / 448, crop.height / 314
    for x0, y0, x1, y1 in MASKS[source]:
        crop.paste((0, 0, 0), (int(x0*sx), int(y0*sy), int(x1*sx), int(y1*sy)))
    resized = crop.resize((224, 224), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.array(resized)).permute(2, 0, 1).contiguous().float().div_(255)
    return tensor.sub_(tensor.new_tensor(MEAN)[:, None, None]).div_(tensor.new_tensor(STD)[:, None, None])
