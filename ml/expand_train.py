"""Étend le train du sous-ensemble 1k à 5 000 images (local_5k.csv).

Rôle : conserver EXACTEMENT les lignes val et test de `local_v1.csv` (pour que
les résultats restent comparables) et tirer 5 000 images train, toujours des
vidéos train d'origine, depuis `labels.csv` (seed 42). A servi à vérifier
l'effet de la quantité de données avant le dataset complet.

Précaution : on vérifie par `assert` qu'aucune vidéo train n'apparaît aussi en
val/test. Le chemin du dataset est passé par `--root` (aucun chemin personnel
n'est codé en dur).

Utilisation :
    python -m ml.expand_train --root "$root"
"""
import argparse
import csv
import random
from pathlib import Path

from ml.prepare_subset import LABEL_MAP


def main(args):
    """Construit local_5k.csv à partir de local_v1.csv et de labels.csv."""
    root = Path(args.root)

    old_csv = Path(args.old_csv)
    new_csv = Path(args.new_csv)

    # Lire notre premier sous-ensemble
    with open(old_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        old_rows = list(reader)

    # Conserver exactement la validation et le test
    eval_rows = [
        row for row in old_rows
        if row["split"] in {"val", "test"}
    ]

    train_videos = {
        row["video_id"] for row in old_rows
        if row["split"] == "train"
    }

    eval_videos = {row["video_id"] for row in eval_rows}
    assert train_videos.isdisjoint(eval_videos)

    # Récupérer davantage d'images des vidéos train
    with open(root / "labels.csv", newline="", encoding="utf-8") as f:
        source_rows = list(csv.DictReader(f))

    train_candidates = []

    for row in source_rows:
        video = row["video"].strip()
        label = row["label"].strip().lower()

        if video not in train_videos:
            continue

        # Exclure les labels ambigus
        if label not in LABEL_MAP:
            continue

        train_candidates.append({
            "image_path": row["image"],
            "video_id": video,
            "piste": row["piste"],
            "angle": row["angle"],
            "label": LABEL_MAP[label],
            "split": "train",
        })

    # Échantillon reproductible
    rng = random.Random(42)

    if len(train_candidates) < 5000:
        raise ValueError("Pas assez d'images train.")

    new_train = rng.sample(train_candidates, 5000)
    new_rows = new_train + eval_rows

    new_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(new_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(new_rows)

    print("Train :", len(new_train))
    print("Validation :", sum(r["split"] == "val" for r in eval_rows))
    print("Test :", sum(r["split"] == "test" for r in eval_rows))
    print("Fichier :", new_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Étendre le train du sous-ensemble 1k à 5k images."
    )
    parser.add_argument(
        "--root", required=True,
        help="Racine du dataset (contient labels.csv)",
    )
    parser.add_argument("--old-csv", default="data/subsets/local_v1.csv")
    parser.add_argument("--new-csv", default="data/subsets/local_5k.csv")

    main(parser.parse_args())
