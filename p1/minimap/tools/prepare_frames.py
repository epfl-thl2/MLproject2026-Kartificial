"""Prépare les images extraites d'une vidéo Mario Kart 8 Deluxe.

1. Garde uniquement les images de course (détection de l'icône du drapeau
   à damier du compteur de tours, présent seulement pendant la course).
2. Découpe la zone de la route (sans bandes noires, interface ni filigrane)
   -> dossier road/
3. Découpe la minimap (pour le test go/no-go du 24 nov.) -> dossier minimap/
4. Écrit index.csv : une ligne par image, avec le score et la décision.

Usage :
    python3 prepare_frames.py FRAMES_DIR OUT_DIR [--threshold 0.8]

Hypothèse : images de 1920x1012 (vidéo ghostsofsociety). Pour une autre
source, refaire le template et vérifier les zones de recadrage ci-dessous.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

# Zones (x0, y0, x1, y1) en pixels sur une image de 1920x1012
ROAD_BOX = (330, 120, 1430, 890)      # route + kart, sans interface
MINIMAP_BOX = (1400, 560, 1800, 900)  # minimap (bas droite)
HUD_SEARCH_BOX = (60, 860, 620, 1012) # zone où chercher le drapeau
EXPECTED_SIZE = (1920, 1012)          # (largeur, hauteur)


def crop(img, box):
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--threshold", type=float, default=0.8,
                    help="score minimal du drapeau pour garder une image")
    ap.add_argument("--template", type=Path,
                    default=Path(__file__).with_name("lap_flag_template.png"))
    args = ap.parse_args()

    tpl = cv2.imread(str(args.template), cv2.IMREAD_GRAYSCALE)
    if tpl is None:
        sys.exit(f"Template introuvable : {args.template}")

    (args.out_dir / "road").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "minimap").mkdir(parents=True, exist_ok=True)

    frames = sorted(args.frames_dir.glob("*.jpg"))
    if not frames:
        sys.exit(f"Aucune image .jpg dans {args.frames_dir}")

    kept = 0
    with open(args.out_dir / "index.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "flag_score", "kept"])
        for f in frames:
            img = cv2.imread(str(f))
            if img is None or (img.shape[1], img.shape[0]) != EXPECTED_SIZE:
                w.writerow([f.name, "", "bad_size"])
                continue
            gray = cv2.cvtColor(crop(img, HUD_SEARCH_BOX), cv2.COLOR_BGR2GRAY)
            score = float(cv2.matchTemplate(
                gray, tpl, cv2.TM_CCOEFF_NORMED).max())
            keep = score >= args.threshold
            w.writerow([f.name, round(score, 3), int(keep)])
            if keep:
                cv2.imwrite(str(args.out_dir / "road" / f.name),
                            crop(img, ROAD_BOX))
                cv2.imwrite(str(args.out_dir / "minimap" / f.name),
                            crop(img, MINIMAP_BOX))
                kept += 1

    print(f"{kept} images de course gardées sur {len(frames)}")
    print(f"Résultats dans {args.out_dir}")


if __name__ == "__main__":
    main()
