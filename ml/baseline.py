
import argparse
import csv
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

LABELS = ["LEFT", "STRAIGHT", "RIGHT"]


def load_data(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        row["label"] = row["label"].strip().upper()
        row["split"] = row["split"].strip().lower()

    return [row for row in rows if row["label"] != "NA"]


def run_baseline(csv_path):
    rows = load_data(csv_path)

    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]

    if not train or not val:
        raise ValueError("Il faut des données train et val.")

    # Vérifier que les vidéos sont indépendantes
    if all("video_id" in r for r in rows):
        train_ids = {r["video_id"] for r in train}
        val_ids = {r["video_id"] for r in val}

        if train_ids & val_ids:
            raise ValueError(
                "Une même vidéo apparaît dans train et val !"
            )
    else:
        raise ValueError("La colonne video_id est obligatoire.")

    counts = Counter(r["label"] for r in train)

    unknown = set(counts) - set(LABELS)
    if unknown:
        raise ValueError(f"Labels inconnus : {unknown}")

    majority_class = counts.most_common(1)[0][0]

    y_true = [r["label"] for r in val]
    y_pred = [majority_class] * len(y_true)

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
    args = parser.parse_args()

    run_baseline(args.csv)
