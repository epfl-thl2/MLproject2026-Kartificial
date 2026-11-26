"""Outil d'annotation manuelle (vérité de référence pour les pseudo-labels).

Étape 1 (UNE seule personne, puis partager sample.csv aux deux autres) :
    python3 annotate.py make-sample FRAMES_DIR PREPARED_DIR

Étape 2 (chacun, avec son numéro 1, 2 ou 3) :
    python3 annotate.py label FRAMES_DIR PREPARED_DIR --person 1

Chaque personne annote 20 images communes + 60 images à elle = 80 images.
Les 20 images communes servent à mesurer si vous êtes d'accord entre vous.

Touches :  g = gauche   t = tout droit   d = droite
           a = ambigu / pas sûr   u = annuler la dernière   q = quitter
(Le travail est sauvegardé à chaque touche ; on peut reprendre plus tard.)

Règle d'annotation : regarde la route sur l'image de GAUCHE. Où la route
va-t-elle dans la prochaine seconde ? L'image de DROITE (1 s plus tard) est
là pour t'aider. Les pseudo-labels automatiques ne sont jamais affichés.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROAD_BOX = (330, 120, 1430, 890)
KEYS = {ord("g"): "gauche", ord("t"): "tout_droit",
        ord("d"): "droite", ord("a"): "ambigu"}
LOOKAHEAD = 5          # image d'aide = 5 images plus tard (1 s à 5 img/s)
MIN_GAP = 8            # écart minimal entre deux images tirées (même course)


def fnum(name):
    return int(Path(name).stem.split("_")[-1])


# ---------------------------------------------------------------- échantillon
def make_sample(prepared, seed=42, n_uniform=100, n_side=50):
    rows = [r for r in csv.DictReader(open(prepared / "labels.csv"))
            if r["dx"] != ""]
    rng = random.Random(seed)
    taken = []  # (segment, numéro)

    def free(r):
        s, n = r["segment"], fnum(r["frame"])
        return all(not (s == ts and abs(n - tn) < MIN_GAP) for ts, tn in taken)

    def pick(pool, n, group):
        out, pool = [], pool[:]
        rng.shuffle(pool)
        for r in pool:
            if len(out) == n:
                break
            if free(r):
                taken.append((r["segment"], fnum(r["frame"])))
                out.append((r["frame"], group))
        return out

    uni = pick(rows, n_uniform, "uniforme")
    gau = pick([r for r in rows if r["label"] == "gauche"], n_side, "pseudo_gauche")
    dro = pick([r for r in rows if r["label"] == "droite"], n_side, "pseudo_droite")

    common = uni[:20]                      # 20 images communes
    rest = uni[20:] + gau + dro
    rng.shuffle(rest)
    out = [(f, "all", g) for f, g in common]
    out += [(f, str(i % 3 + 1), g) for i, (f, g) in enumerate(rest)]
    with open(prepared / "sample.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "assigned", "group"])
        w.writerows(out)
    print(f"sample.csv : {len(out)} images "
          f"(20 communes + {len(rest)} réparties sur 3 personnes)")


# ----------------------------------------------------------------- annotation
def road(frames_dir, name):
    img = cv2.imread(str(frames_dir / name))
    x0, y0, x1, y1 = ROAD_BOX
    return img[y0:y1, x0:x1]


def build_view(frames_dir, name, text):
    big = cv2.resize(road(frames_dir, name), (880, 616))
    nxt = frames_dir / f"{Path(name).stem.rsplit('_', 1)[0]}_{fnum(name) + LOOKAHEAD:05d}.jpg"
    small = np.zeros((308, 440, 3), np.uint8)
    if nxt.exists():
        small = cv2.resize(road(frames_dir, nxt.name), (440, 308))
    canvas = np.zeros((700, 1340, 3), np.uint8)
    canvas[10:626, 10:890] = big
    canvas[10:318, 900:1340] = small
    put = lambda s, y, c=(255, 255, 255): cv2.putText(
        canvas, s, (10 if y > 640 else 905, y), cv2.FONT_HERSHEY_SIMPLEX,
        0.6, c, 1, cv2.LINE_AA)
    put("+1 s (aide)", 345, (0, 255, 255))
    put("g = gauche   t = tout droit   d = droite", 660)
    put("a = ambigu   u = annuler   q = quitter", 685)
    put(text, 400, (0, 255, 0))
    return canvas


def load_ann(path):
    if not path.exists():
        return []
    return [(r["frame"], r["label"]) for r in csv.DictReader(open(path))]


def save_ann(path, ann):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "label"])
        w.writerows(ann)


def label(frames_dir, prepared, person, out_dir):
    rows = [r for r in csv.DictReader(open(prepared / "sample.csv"))
            if r["assigned"] in ("all", str(person))]
    random.Random(100 + person).shuffle(rows)       # mélange l'ordre
    names = [r["frame"] for r in rows]
    path = out_dir / f"annotations_p{person}.csv"
    ann = load_ann(path)
    done = {f for f, _ in ann}
    todo = [n for n in names if n not in done]
    print(f"{len(done)} déjà faites, {len(todo)} restantes (total {len(names)})")

    i = 0
    while i < len(todo):
        name = todo[i]
        view = build_view(frames_dir, name,
                          f"{len(ann) + 1} / {len(names)}")
        cv2.imshow("annotation", view)
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("u") and ann:
            last, _ = ann.pop()
            todo.insert(i, last)
            save_ann(path, ann)
            continue
        if k in KEYS:
            ann.append((name, KEYS[k]))
            save_ann(path, ann)
            i += 1
    cv2.destroyAllWindows()
    print(f"{len(ann)} annotations dans {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make-sample", "label"])
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("prepared_dir", type=Path)
    ap.add_argument("--person", type=int, choices=[1, 2, 3])
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()
    if a.mode == "make-sample":
        make_sample(a.prepared_dir)
    else:
        if a.person is None:
            sys.exit("Ajoute --person 1, 2 ou 3")
        label(a.frames_dir, a.prepared_dir, a.person,
              a.out_dir or a.prepared_dir)


if __name__ == "__main__":
    main()
