"""Vidéo de contrôle : rejoue une course avec le label incrusté.

Chaque image de la course est affichée en entier (minimap comprise), avec
une grande flèche : ← gauche, ↑ tout droit, → droite, et l'angle mesuré.
Les images exclues (NA) sont marquées en gris.

Usage (depuis ~/kart-data) :
    python3 tools/label_video.py ghosts_mushroom_cup 0
    -> qa/videos/ghosts_mushroom_cup_c0.mp4   (5 images/s = vitesse réelle)
"""
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

W, H = 960, 506  # taille de sortie (moitié du 1920x1012)
COLORS = {"gauche": (255, 160, 0), "tout_droit": (0, 220, 0),
          "droite": (0, 140, 255), "NA": (150, 150, 150)}  # BGR


def draw_arrow(img, label):
    cx, cy, L = W // 2, 70, 45
    col = COLORS[label]
    if label == "gauche":
        p1, p2 = (cx + L, cy), (cx - L, cy)
    elif label == "droite":
        p1, p2 = (cx - L, cy), (cx + L, cy)
    elif label == "tout_droit":
        p1, p2 = (cx, cy + L), (cx, cy - L)
    else:
        return
    cv2.arrowedLine(img, p1, p2, (0, 0, 0), 16, tipLength=0.45)
    cv2.arrowedLine(img, p1, p2, col, 10, tipLength=0.45)


def main():
    video, seg = sys.argv[1], sys.argv[2]
    root = Path(".")
    rows = [r for r in csv.DictReader(open(root / "prepared" / video / "minimap_labels.csv"))
            if r["segment"] == seg]
    if not rows:
        sys.exit(f"Aucune image pour {video}, course {seg}")
    out = root / "qa" / "videos" / f"{video}_c{seg}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H}", "-r", "5", "-i", "-", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(out)],
        stdin=subprocess.PIPE)
    for r in rows:
        img = cv2.resize(cv2.imread(str(root / "frames" / video / r["frame"])), (W, H))
        lab = r["label"]
        cv2.rectangle(img, (W // 2 - 190, 10), (W // 2 + 190, 150), (0, 0, 0), -1)
        draw_arrow(img, lab)
        txt = "exclu (NA)" if lab == "NA" else f"{lab}  {float(r['angle']):+.0f} deg"
        cv2.putText(img, txt, (W // 2 - 170, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    COLORS[lab], 2, cv2.LINE_AA)
        cv2.putText(img, r["frame"], (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        ff.stdin.write(np.ascontiguousarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"{len(rows)} images -> {out}")


if __name__ == "__main__":
    main()
