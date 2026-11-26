"""Pseudo-labels de direction (gauche / tout_droit / droite) par flot optique.

Pour chaque image t d'une course, on mesure de combien le décor lointain
(moitié haute de la zone route) glisse horizontalement entre t et t+K.
  - décor qui glisse vers la droite  -> le kart tourne à gauche
  - décor qui glisse vers la gauche  -> le kart tourne à droite
  - peu de mouvement                 -> tout droit

ATTENTION : ce sont des PSEUDO-labels (estimations), à vérifier à la main
sur ~200 images. Le CNN ne doit recevoir en entrée que l'image t (ou des
images passées), jamais t+K : sinon il triche (fuite de données).

Usage :
    python3 pseudo_labels.py FRAMES_DIR PREPARED_DIR [--k 3] [--threshold 1.0]
    python3 pseudo_labels.py FRAMES_DIR PREPARED_DIR --relabel --threshold 1.5

PREPARED_DIR doit contenir index.csv (créé par prepare_frames.py).
Le résultat est écrit dans PREPARED_DIR/labels.csv.
--relabel recalcule seulement les labels avec un autre seuil (instantané).
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROAD_BOX = (330, 120, 1430, 890)  # même zone route que prepare_frames.py
BG_FRACTION = 0.45                # moitié haute = décor lointain (sans le kart)
SMALL = (330, 104)                # taille de travail (largeur, hauteur)


def background_gray(path):
    img = cv2.imread(str(path))
    x0, y0, x1, y1 = ROAD_BOX
    road = img[y0:y1, x0:x1]
    bg = road[: int(road.shape[0] * BG_FRACTION)]
    return cv2.resize(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), SMALL)


def frame_number(name):
    return int(Path(name).stem.split("_")[-1])


def segments_from_index(index_csv):
    """Blocs de numéros consécutifs d'images gardées (une course = un bloc)."""
    kept = []
    with open(index_csv) as fh:
        for r in csv.DictReader(fh):
            if r["kept"] == "1":
                kept.append(r["frame"])
    kept.sort(key=frame_number)
    segs, cur = [], []
    for name in kept:
        if cur and frame_number(name) != frame_number(cur[-1]) + 1:
            segs.append(cur)
            cur = []
        cur.append(name)
    if cur:
        segs.append(cur)
    return segs


def to_label(dx, thr):
    if dx > thr:
        return "gauche"
    if dx < -thr:
        return "droite"
    return "tout_droit"


def summary(rows):
    lab = [r for r in rows if r["label"] != "NA"]
    dxs = np.array([float(r["dx"]) for r in lab])
    print(f"{len(lab)} images labellisées sur {len(rows)}")
    for c in ("gauche", "tout_droit", "droite"):
        n = sum(r["label"] == c for r in lab)
        print(f"  {c:11s} {n:5d}  ({100 * n / max(len(lab), 1):.0f} %)")
    if len(dxs):
        q = np.percentile(dxs, [5, 25, 50, 75, 95])
        print("dx (pixels, percentiles 5/25/50/75/95) :",
              " ".join(f"{v:.2f}" for v in q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("prepared_dir", type=Path)
    ap.add_argument("--k", type=int, default=3,
                    help="écart en images (3 images = 0,6 s à 5 images/s)")
    ap.add_argument("--threshold", type=float, default=1.0,
                    help="seuil |dx| (pixels) sous lequel on dit tout droit")
    ap.add_argument("--relabel", action="store_true",
                    help="recalcule les labels depuis labels.csv existant")
    args = ap.parse_args()
    out = args.prepared_dir / "labels.csv"
    fields = ["frame", "segment", "dx", "mag", "label"]

    if args.relabel:
        with open(out) as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            if r["dx"] != "":
                r["label"] = to_label(float(r["dx"]), args.threshold)
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        summary(rows)
        return

    index_csv = args.prepared_dir / "index.csv"
    if not index_csv.exists():
        sys.exit("index.csv introuvable : lance d'abord prepare_frames.py")
    segs = segments_from_index(index_csv)
    print(f"{len(segs)} course(s) détectée(s) : "
          + ", ".join(str(len(s)) for s in segs) + " images")

    rows = []
    for si, seg in enumerate(segs):
        cache = {}

        def get(i):
            if i not in cache:
                cache[i] = background_gray(args.frames_dir / seg[i])
            return cache[i]

        for i, name in enumerate(seg):
            if i + args.k >= len(seg):
                rows.append({"frame": name, "segment": si, "dx": "",
                             "mag": "", "label": "NA"})
                continue
            flow = cv2.calcOpticalFlowFarneback(
                get(i), get(i + args.k), None, 0.5, 3, 15, 3, 5, 1.2, 0)
            dx = float(np.median(flow[..., 0]))
            mag = float(np.mean(np.linalg.norm(flow, axis=2)))
            rows.append({"frame": name, "segment": si,
                         "dx": round(dx, 3), "mag": round(mag, 3),
                         "label": to_label(dx, args.threshold)})
            cache.pop(i - 1, None)

    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary(rows)
    print(f"Écrit : {out}")


if __name__ == "__main__":
    main()
