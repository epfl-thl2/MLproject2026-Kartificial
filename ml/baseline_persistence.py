"""Baseline de persistance pour la tâche anticipative.

La persistance prédit que la direction FUTURE sera identique à la
direction ACTUELLE : prediction = current_label, cible = label.

C'est une référence "oracle" : elle suppose que l'on connaît parfaitement
la direction actuelle (colonne `current_label` annotée), ce qu'aucun
modèle ne sait faire (E0 ≈ 64 % d'accuracy sur la direction actuelle).
Son score mesure donc à quel point la tâche anticipative est différente
de la tâche actuelle : 1 - taux de changement de label.

Elle est comparée à B0 (classe majoritaire du train, label futur).
Seuls train et val sont autorisés.

Exemple :
    python -m ml.baseline_persistence \
      --csv data/subsets/full_v1_future_h5.csv --split val
"""
import argparse
import csv
import json
from collections import Counter

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from ml.dataset import LABEL_TO_ID

CLASSES = ["LEFT", "STRAIGHT", "RIGHT"]


def read_split(csv_path, split):
    """Lignes d'un split du CSV anticipatif (erreur si le split est vide)."""
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]

    if not rows:
        raise ValueError(f"Aucune ligne pour le split {split}")

    return rows


def ids(rows, column):
    """Tableau NumPy des identifiants de classe d'une colonne de labels."""
    return np.array([LABEL_TO_ID[r[column]] for r in rows])


def scores(y_true, y_pred):
    """Métriques globales et par classe (accuracy, macro-F1, precision/
    recall/F1/support, nombre de prédictions, matrice de confusion).

    Fonction réutilisée par `evaluate_future` pour tous les prédicteurs.
    """
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )

    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=[0, 1, 2],
            average="macro", zero_division=0,
        )),
        "per_class": {
            c: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
                "predicted": int((y_pred == i).sum()),
            }
            for i, c in enumerate(CLASSES)
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1, 2]
        ).tolist(),
    }


def persistence_baseline(rows):
    """Prédit le label futur par le label actuel."""
    return scores(ids(rows, "label"), ids(rows, "current_label"))


def majority_baseline(train_rows, eval_rows):
    """B0 : classe majoritaire du label futur du train."""
    majority = Counter(r["label"] for r in train_rows).most_common(1)[0][0]
    y_true = ids(eval_rows, "label")
    y_pred = np.full_like(y_true, LABEL_TO_ID[majority])

    result = scores(y_true, y_pred)
    result["majority_class"] = majority

    return result


def print_scores(name, s):
    """Affiche le dictionnaire de métriques renvoyé par `scores`."""
    print(f"\n=== {name} (n={s['n']}) ===")
    print(f"Accuracy : {s['accuracy']:.4f}   Macro-F1 : {s['macro_f1']:.4f}")
    print(f"{'classe':<10}{'precision':>10}{'recall':>9}{'f1':>9}"
          f"{'support':>9}{'n_préd':>8}")

    for c, v in s["per_class"].items():
        print(f"{c:<10}{v['precision']:>10.4f}{v['recall']:>9.4f}"
              f"{v['f1']:>9.4f}{v['support']:>9}{v['predicted']:>8}")

    print("Matrice de confusion (lignes=cible future, colonnes=prédit) :")
    for c, row in zip(CLASSES, s["confusion_matrix"]):
        print(f"  {c:<9}{row}")


def main(args):
    """Calcule la persistance oracle et B0 sur le split choisi (train/val)."""
    eval_rows = read_split(args.csv, args.split)

    # Un CSV anticipatif ne doit contenir qu'un seul horizon
    horizon = {int(r["horizon_frames"]) for r in eval_rows}

    if len(horizon) != 1:
        raise ValueError(f"Horizons multiples dans le CSV : {horizon}")

    horizon = horizon.pop()
    train_rows = read_split(args.csv, "train")

    persistence = persistence_baseline(eval_rows)
    majority = majority_baseline(train_rows, eval_rows)

    print(f"Horizon : {horizon} frames ({horizon / 5:.1f} s à 5 FPS) "
          f"| split évalué : {args.split}")
    print_scores("Persistance (label actuel -> futur, oracle)", persistence)
    print_scores(
        f"B0 majoritaire du train ({majority['majority_class']})",
        majority,
    )

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({
                "horizon_frames": horizon,
                "split": args.split,
                "persistence": persistence,
                "majority": majority,
            }, f, indent=2, ensure_ascii=False)

        print("\nRésultats :", args.out_json)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument("--csv", required=True)
    parser.add_argument(
        "--split", choices=["train", "val"], default="val"
    )
    parser.add_argument("--out-json")

    main(parser.parse_args())
