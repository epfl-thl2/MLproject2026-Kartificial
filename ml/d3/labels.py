"""Labels de direction à partir de la trajectoire de l'icône sur la minimap.

Entrée : PREPARED_DIR/minimap_track.csv (créé par track_minimap.py)
Sortie : PREPARED_DIR/minimap_labels.csv (frame, segment, angle, label)

Pour l'image t : direction actuelle = p(t+A) - p(t),
direction future = p(t+B) - p(t+A). L'angle signé entre les deux
(en degrés, positif = virage à droite) donne le label.
Le futur ne sert QU'À fabriquer le label ; le CNN ne voit que l'image t.

Sont marquées NA (à ne pas utiliser) :
  - le compte à rebours : images du début tant que l'icône n'a pas bougé ;
  - l'arrivée : les END_TRIM dernières images (bannière FINISH, puis le jeu
    conduit tout seul) ;
  - les images sans « futur » (fin de course) ;
  - les courses entières où le suivi de l'icône est mauvais (minimap masquée
    par le joueur) : score médian < MIN_SCORE ou plus de MAX_JUMPS de sauts.

Usage : python -m ml.d3.labels PREPARED_DIR [--a 3] [--b 8] [--threshold 15]
5 images = 1 s. Les options par défaut reproduisent le réglage P1 v3.
"""
import argparse, csv
from pathlib import Path
import numpy as np


def _rolling(p, size, fn):
    pad = size // 2
    q = np.pad(p, ((pad, pad), (0, 0)), mode="edge")
    return np.stack([fn(q[i:i + size], axis=0) for i in range(len(p))])


MIN_SCORE = 0.85   # score médian du suivi en dessous duquel la course est exclue
MAX_JUMPS = 0.05   # part maximale de sauts > 30 px entre deux images
END_TRIM = 20      # 4 s : bannière FINISH + conduite automatique après l'arrivée
START_MOVE_PX = 3  # l'icône doit avoir bougé de 3 px pour que la course commence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prepared_dir", type=Path)
    ap.add_argument("--a", type=int, default=3)
    ap.add_argument("--b", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=15.0)
    args = ap.parse_args()
    if not 0 < args.a < args.b or args.threshold < 0:
        ap.error("Require 0 < a < b and a nonnegative threshold")
    with (args.prepared_dir / "minimap_track.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seg = np.array([int(r["segment"]) for r in rows])
    score = np.array([float(r.get("score", 1) or 1) for r in rows])
    xy = np.array([[float(r["x"]), float(r["y"])] for r in rows])
    out = []
    for g in sorted(set(seg)):
        ii = np.where(seg == g)[0]
        p = _rolling(xy[ii], 5, np.median)   # retire les sauts
        p = _rolling(p, 3, np.mean)          # lisse
        raw = xy[ii]
        jumps = np.mean(np.hypot(*np.diff(raw, axis=0).T) > 30) if len(raw) > 1 else 1
        if np.median(score[ii]) < MIN_SCORE or jumps > MAX_JUMPS:
            print(f"course {g} exclue : score médian {np.median(score[ii]):.2f}, "
                  f"sauts {100 * jumps:.0f} % (minimap absente ?)")
            out += [[rows[i]["frame"], g, "", "NA"] for i in ii]
            continue
        start = next((k for k in range(len(raw))
                      if np.hypot(*(raw[k] - raw[0])) > START_MOVE_PX), len(raw))
        for k, i in enumerate(ii):
            name = rows[i]["frame"]
            if k < start or k >= len(ii) - END_TRIM or k + args.b >= len(ii):
                out.append([name, g, "", "NA"])
                continue
            d1, d2 = p[k + args.a] - p[k], p[k + args.b] - p[k + args.a]
            if np.linalg.norm(d1) < 1 or np.linalg.norm(d2) < 1:
                out.append([name, g, 0.0, "tout_droit"])
                continue
            ang = float(np.degrees(np.arctan2(d1[0] * d2[1] - d1[1] * d2[0], d1 @ d2)))
            lab = ("droite" if ang > args.threshold
                   else "gauche" if ang < -args.threshold else "tout_droit")
            out.append([name, g, round(ang, 2), lab])
    with open(args.prepared_dir / "minimap_labels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "segment", "angle", "label"])
        w.writerows(out)
    labs = [r[3] for r in out if r[3] != "NA"]
    if labs:
        for c in ("gauche", "tout_droit", "droite"):
            print(f"{c:11s} {labs.count(c):5d} ({100 * labs.count(c) / len(labs):.0f} %)")
    else:
        print("Aucun label valide. Vérifier la durée et la qualité du suivi.")
    print(f"Écrit : {args.prepared_dir / 'minimap_labels.csv'}")


if __name__ == "__main__":
    main()
