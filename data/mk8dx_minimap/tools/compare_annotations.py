"""Compare les annotations manuelles entre elles et avec les labels automatiques.

Usage : python3 compare_annotations.py PREPARED_DIR
Lit annotations_p1/2/3.csv (ceux qui existent), sample.csv,
labels.csv (flot optique) et minimap_labels.csv (minimap).
"""
import csv, sys
from itertools import combinations
from pathlib import Path

prep = Path(sys.argv[1])
ann = {}
for p in (1, 2, 3):
    f = prep / f"annotations_p{p}.csv"
    if f.exists():
        ann[p] = {r["frame"]: r["label"] for r in csv.DictReader(open(f))}
        print(f"Personne {p} : {len(ann[p])} annotations")
common = [r["frame"] for r in csv.DictReader(open(prep / "sample.csv")) if r["assigned"] == "all"]

print("\n1) Accord entre humains (20 images communes, hors 'ambigu')")
for a, b in combinations(sorted(ann), 2):
    v = [f for f in common if f in ann[a] and f in ann[b]
         and "ambigu" not in (ann[a][f], ann[b][f])]
    if v:
        n = sum(ann[a][f] == ann[b][f] for f in v)
        print(f"  P{a} vs P{b} : {n}/{len(v)} = {100 * n / len(v):.0f} %")

print("\n2) Accord humains vs labels automatiques (toutes les images annotées)")
for fname, title in (("labels.csv", "flot optique"), ("minimap_labels.csv", "minimap")):
    f = prep / fname
    if not f.exists():
        continue
    auto = {r["frame"]: r["label"] for r in csv.DictReader(open(f))}
    for p in sorted(ann):
        v = [x for x in ann[p] if ann[p][x] != "ambigu" and auto.get(x, "NA") != "NA"]
        n = sum(ann[p][x] == auto[x] for x in v)
        print(f"  {title:12s} P{p} : {n}/{len(v)} = {100 * n / max(len(v), 1):.0f} %")
