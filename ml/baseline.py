"""Baseline B0 : prédire toujours la classe majoritaire du train.

Rôle : donner le plancher de performance du problème. B0 ne regarde jamais
l'image ; il prédit pour toutes les images de validation la classe la plus
fréquente du train (STRAIGHT sur ce dataset). Une accuracy « correcte » qui
vient seulement du déséquilibre des classes se détecte ainsi : B0 obtient
~52 % d'accuracy mais ~0,23 de macro-F1 sur la validation complète.

Le module expose aussi `load_data` et `LABELS`, réutilisés par `baseline_b1`.

Utilisation :
    python -m ml.baseline --csv data/subsets/full_v1.csv
"""
import argparse
import csv
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Ordre canonique des classes (identique à LABEL_TO_ID de ml.dataset)
LABELS = ["LEFT", "STRAIGHT", "RIGHT"]


def load_data(csv_path):
    """Lit un CSV (image_path, label, split, video_id, ...) en liste de dicts.

    Normalise les labels (majuscules) et les splits (minuscules) puis écarte
    les lignes « NA » (images de fin de course sans direction).
    """
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        row["label"] = row["label"].strip().upper()
        row["split"] = row["split"].strip().lower()

    return [row for row in rows if row["label"] != "NA"]


def run_baseline(csv_path, split_key="video_id"):
    """Calcule et affiche les résultats de B0 sur le split de validation."""
    rows = load_data(csv_path)

    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]

    if not train or not val:
        raise ValueError("Il faut des données train et val.")

    if any(not row.get(split_key, "").strip() for row in train + val):
        raise ValueError(f"Missing {split_key} in train or validation")
    if {row[split_key].strip() for row in train} & {row[split_key].strip() for row in val}:
        raise ValueError(f"Overlapping {split_key} between train and validation")

    # La classe majoritaire est calculée sur le TRAIN uniquement
    counts = Counter(r["label"] for r in train)

    unknown = set(counts) - set(LABELS)
    if unknown:
        raise ValueError(f"Labels inconnus : {unknown}")

    majority_class = counts.most_common(1)[0][0]

    y_true = [r["label"] for r in val]
    y_pred = [majority_class] * len(y_true)  # même prédiction partout

    print("Distribution train :", counts)
    print("Classe majoritaire :", majority_class)
    print("Accuracy :", round(accuracy_score(y_true, y_pred), 4))

    print("\nRapport de classification :")
    print(classification_report(
        y_true, y_pred,
        labels=LABELS,
        zero_division=0,
    ))

    print("Matrice de confusion :")
    print(confusion_matrix(y_true, y_pred, labels=LABELS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--split-by-track", action="store_true")
    args = parser.parse_args()

    run_baseline(args.csv, split_key="piste" if args.split_by_track else "video_id")
