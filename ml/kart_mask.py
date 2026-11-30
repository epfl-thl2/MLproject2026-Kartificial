"""Masque historique des checkpoints v3 sur les images recadrées."""

import numpy as np
from PIL import Image


KART_MASK = {
    "ghosts": ((185, 160, 330, 225), (155, 220, 360, 314)),
    "nml": ((195, 118, 320, 215), (160, 210, 355, 314)),
}


def mask_rgb_image(image, video):
    """Applique le masque de référence 448×314 à une image PIL RGB."""
    pixels = np.array(image)
    sx, sy = image.width / 448, image.height / 314
    boxes = KART_MASK["nml" if video.startswith("nml") else "ghosts"]
    for x0, y0, x1, y1 in boxes:
        pixels[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)] = 0
    return Image.fromarray(pixels)
