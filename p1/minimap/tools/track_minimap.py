"""Suit l'icône du joueur sur la minimap pour chaque image de course.

Méthode en 2 passes, valable pour n'importe quel personnage :
 1. sur ~60 images, on cherche l'ANNEAU gris foncé qui entoure l'icône
    (template avec masque en anneau, le visage est ignoré) ;
 2. on découpe l'icône trouvée avec le meilleur score : elle devient le
    template du personnage de CETTE vidéo (sauvé dans icon_template.png),
    puis on suit l'icône sur toutes les images avec ce template.

Sortie : PREPARED_DIR/minimap_track.csv (frame, segment, x, y, score)
Usage  : python3 track_minimap.py FRAMES_DIR PREPARED_DIR [ICON.png]
         ICON.png : modèle d'icône imposé (ex. quand un fantôme apparaît aussi
         sur la minimap et trompe la détection automatique).
"""
import csv, sys
from pathlib import Path
import cv2
import numpy as np

import os
SEARCH_BOX = (1380, 520, 1860, 960)   # zone de la minimap (image 1920x1012)
# Autre disposition (vidéos DLC du dataset v5, minimap ailleurs) :
# MINIMAP_BOX="x0,y0,x1,y1" python3 track_minimap.py ...   (sans la variable : v3 inchangé)
if os.environ.get("MINIMAP_BOX"):
    SEARCH_BOX = tuple(int(v) for v in os.environ["MINIMAP_BOX"].split(","))
R = 34                                 # demi-taille du template (68x68)
RING = (24, 31)                        # rayons intérieur/extérieur de l'anneau


def fnum(n):
    return int(Path(n).stem.split("_")[-1])


def ring_template():
    tpl = cv2.imread(str(Path(__file__).with_name("minimap_ring_template.png")),
                     cv2.IMREAD_GRAYSCALE)
    yy, xx = np.mgrid[-R:R, -R:R]
    d = np.sqrt(xx ** 2 + yy ** 2)
    mask = ((d >= RING[0]) & (d <= RING[1])).astype(np.uint8) * 255
    return tpl, mask


HALF = 20  # le template du personnage fait 40x40


def find_icon_template(frames, kept, prepared, n_samples=60):
    """Trouve l'icône du joueur sans connaître le personnage.

    1. Sur ~60 images, on repère un candidat par image avec le masque en
       anneau (le visage est ignoré).
    2. On garde le candidat qu'on retrouve (score >= 0.8) dans le plus
       d'images : la vraie icône est présente partout, un bout de décor non.
    """
    tpl, mask = ring_template()
    x0, y0, x1, y1 = SEARCH_BOX
    imgs, cands = [], []
    for name in kept[:: max(1, len(kept) // n_samples)]:
        img = cv2.imread(str(frames / name))[y0:y1, x0:x1]
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # CCOEFF (et non CCORR) : ignore la luminosité moyenne, sinon un
        # fond clair et uniforme (ciel) peut l'emporter sur l'icône
        r = cv2.matchTemplate(g, tpl, cv2.TM_CCOEFF_NORMED, mask=mask)
        r[~np.isfinite(r)] = 0
        _, _, _, (px, py) = cv2.minMaxLoc(r)
        cx, cy = px + R, py + R
        crop = img[cy - HALF:cy + HALF, cx - HALF:cx + HALF]
        imgs.append(img)
        # garde-fou : l'icône est très contrastée, un bout de ciel non
        if crop.shape[:2] == (2 * HALF, 2 * HALF) and crop.std() > 30:
            cands.append(crop.copy())
    best, best_n = None, -1
    for c in cands:
        n = sum(cv2.minMaxLoc(cv2.matchTemplate(im, c, cv2.TM_CCOEFF_NORMED))[1] >= 0.8
                for im in imgs)
        if n > best_n:
            best, best_n = c, n
    cv2.imwrite(str(prepared / "icon_template.png"), best)
    print(f"Icône retrouvée dans {best_n}/{len(imgs)} images échantillons "
          f"-> {prepared / 'icon_template.png'}")
    if best_n < 0.7 * len(imgs):
        print("ATTENTION : icône peu fiable, vérifie icon_template.png "
              "et check_trajectoires.png")
    return best


def main():
    frames, prepared = Path(sys.argv[1]), Path(sys.argv[2])
    kept = sorted((r["frame"] for r in csv.DictReader(open(prepared / "index.csv"))
                   if r["kept"] == "1"), key=fnum)
    if len(sys.argv) > 3:
        icon = cv2.imread(sys.argv[3])
        cv2.imwrite(str(prepared / "icon_template.png"), icon)
        print(f"Icône imposée : {sys.argv[3]}")
    else:
        icon = find_icon_template(frames, kept, prepared)
    seg, prev, rows = -1, None, []
    x0, y0, x1, y1 = SEARCH_BOX
    for name in kept:
        n = fnum(name)
        if prev is None or n != prev + 1:
            seg += 1
        prev = n
        img = cv2.imread(str(frames / name))[y0:y1, x0:x1]
        r = cv2.matchTemplate(img, icon, cv2.TM_CCOEFF_NORMED)
        _, s, _, (px, py) = cv2.minMaxLoc(r)
        rows.append([name, seg, px + HALF + x0, py + HALF + y0, round(float(s), 3)])
    with open(prepared / "minimap_track.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "segment", "x", "y", "score"])
        w.writerows(rows)
    print(f"{len(rows)} images suivies, {seg + 1} course(s) -> {prepared / 'minimap_track.csv'}")


if __name__ == "__main__":
    main()
