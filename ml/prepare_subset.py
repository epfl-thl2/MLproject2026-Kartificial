"""Prépare le premier sous-ensemble de développement (local_v1.csv).

Rôle : à partir de `labels.csv`, tirer un échantillon reproductible (seed 42)
de 1 000 images train, 300 val et 300 test, avec le même split par vidéo que
le dataset complet. Ce sous-ensemble a servi à valider le pipeline (loaders,
baselines, premiers ResNet18) avant de passer au dataset complet. Ses chiffres
ne sont PAS comparables à ceux du dataset complet (validation différente).

Les labels « ambigu » et « na » sont exclus ; une classe absente d'un split
provoque une erreur. Colonnes de sortie : image_path, video_id, piste, angle,
label, split (la colonne `angle` n'est pas utilisée comme entrée du modèle).

Utilisation :
    python -m ml.prepare_subset --root "$root" --out data/subsets/local_v1.csv
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path

# Valeurs de labels du fichier source -> classes du projet
LABEL_MAP = {
    "gauche": "LEFT",
    "tout_droit": "STRAIGHT",
    "droite": "RIGHT",
}

# Affectation d'un split à chaque vidéo (jamais de mélange intra-vidéo)
VIDEO_SPLIT = {
    "ghosts_mushroom_cup": "train",
    "ghosts_flower_cup": "train",
    "ghosts_star_cup": "train",
    "ghosts_special_cup": "val",
    "ghosts_egg_cup": "test",
}


def main(args):
    """Construit et sauvegarde le sous-ensemble échantillonné."""
    root = Path(args.root)
    rng = random.Random(42)  # échantillonnage reproductible

    with open(root / "labels.csv", newline="", encoding="utf-8") as f:
        source_rows = list(csv.DictReader(f))

    groups = {"train": [], "val": [], "test": []}

    for row in source_rows:
        label = row["label"].strip().lower()

        # Ne pas entraîner notre classifieur sur les ambiguïtés
        if label in {"ambigu", "na"}:
            continue

        if label not in LABEL_MAP:
            raise ValueError(f"Label inconnu : {label}")

        video = row["video"].strip()

        if video not in VIDEO_SPLIT:
            raise ValueError(f"Vidéo inconnue : {video}")

        split = VIDEO_SPLIT[video]

        groups[split].append({
            "image_path": row["image"],
            "video_id": video,
            "piste": row["piste"],
            "angle": row["angle"],
            "label": LABEL_MAP[label],
            "split": split,
        })

    limits = {
        "train": args.n_train,
        "val": args.n_val,
        "test": args.n_test,
    }

    selected = []

    for split, limit in limits.items():
        available = groups[split]

        if len(available) < limit:
            raise ValueError(
                f"{split}: {len(available)} images, "
                f"mais {limit} demandées"
            )

        # Tirage sans remise de `limit` images dans le split
        sample = rng.sample(available, limit)
        selected.extend(sample)

        counts = Counter(row["label"] for row in sample)

        print(f"\n{split.upper()} : {len(sample)} images")
        print("Distribution :", dict(counts))

        # Les trois classes doivent exister dans chaque split
        if len(counts) != 3:
            raise ValueError(
                f"Une classe est absente du split {split}"
            )

    # Vérification des images sélectionnées
    for row in selected:
        path = root / row["image_path"]
        if not path.is_file():
            raise FileNotFoundError(path)

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path", "video_id", "piste",
                "angle", "label", "split"
            ],
        )
        writer.writeheader()
        writer.writerows(selected)

    print(f"\nSous-ensemble sauvegardé : {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--root", required=True)
    parser.add_argument(
        "--out", default="data/subsets/local_v1.csv"
    )
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-val", type=int, default=300)
    parser.add_argument("--n-test", type=int, default=300)

    main(parser.parse_args())
