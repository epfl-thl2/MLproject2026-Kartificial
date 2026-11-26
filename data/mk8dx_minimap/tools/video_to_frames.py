"""Découpe une vidéo Mario Kart 8 Deluxe en images au MÊME format que le dataset
de P2 (route recadrée, sans interface, 448x314), sans labels.

Usage :
    pip3 install opencv-python
    python3 video_to_frames.py MA_VIDEO.mp4 DOSSIER_SORTIE [--fps 5] [--start 0] [--duration 60]

Résultat :
    DOSSIER_SORTIE/images/<nom>_00001.jpg ...
    DOSSIER_SORTIE/frames.csv   (image, temps en secondes)

Formats acceptés : capture de jeu en 16:9 (1920x1080, 1280x720...) ou au format
de nos vidéos YouTube (1920x1012 avec bandes noires). Le script détecte le cas
d'après les proportions de l'image.

Attention : une vidéo FILMÉE avec un téléphone devant un écran (perspective,
bords, reflets) n'est pas au bon format : il faut d'abord recadrer l'écran.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

REF_W, REF_H = 1920, 1012                  # format de référence du dataset
GAME_W = 1800                              # zone de jeu 16:9 dans ce format
ROAD_BOX = (330, 120, 1430, 890)           # zone route (identique au dataset)
OUT_SIZE = (448, 314)                      # taille finale des images


def to_reference(frame):
    """Ramène une image au format de référence 1920x1012 (bandes noires incluses)."""
    h, w = frame.shape[:2]
    ratio = w / h
    if abs(ratio - REF_W / REF_H) < 0.03:            # déjà au format des vidéos YouTube
        return cv2.resize(frame, (REF_W, REF_H))
    if abs(ratio - 16 / 9) < 0.03:                    # capture plein écran 16:9
        game = cv2.resize(frame, (GAME_W, REF_H))
        pad = (REF_W - GAME_W) // 2
        return cv2.copyMakeBorder(game, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=0)
    sys.exit(f"Format {w}x{h} non reconnu (attendu : 16:9 ou 1920x1012). "
             "Vidéo filmée au téléphone ? Il faut d'abord recadrer l'écran.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--fps", type=float, default=5.0, help="images par seconde (5 = comme le dataset)")
    ap.add_argument("--start", type=float, default=0.0, help="début en secondes")
    ap.add_argument("--duration", type=float, default=None, help="durée en secondes (défaut : tout)")
    a = ap.parse_args()

    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        sys.exit(f"Impossible d'ouvrir {a.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    name = a.video.stem
    img_dir = a.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    end = a.start + a.duration if a.duration else None
    next_t, k, rows = a.start, 0, []
    x0, y0, x1, y1 = ROAD_BOX
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if end is not None and t > end:
            break
        if t + 0.5 / src_fps < next_t:               # on garde une image toutes les 1/fps s
            continue
        next_t += 1 / a.fps
        k += 1
        road = to_reference(frame)[y0:y1, x0:x1]
        out = cv2.resize(road, OUT_SIZE, interpolation=cv2.INTER_LINEAR)
        fname = f"{name}_{k:05d}.jpg"
        cv2.imwrite(str(img_dir / fname), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        rows.append([f"images/{fname}", round(t, 2)])

    with open(a.out_dir / "frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "temps_s"])
        w.writerows(rows)
    print(f"{k} images -> {img_dir}")
    print("Note : les menus et écrans hors course ne sont pas retirés.")


if __name__ == "__main__":
    main()
