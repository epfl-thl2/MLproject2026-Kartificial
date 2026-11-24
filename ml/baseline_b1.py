"""Baseline B1 : régression logistique sur pixels gris aplatis.

Rôle : une baseline « classique » sans réseau convolutif ni transfert
d'apprentissage. Chaque image est réduite à 64 x 36 pixels en niveaux de gris
puis aplatie en un vecteur de 2 304 valeurs ; un `StandardScaler` suivi d'une
`LogisticRegression` (classes rééquilibrées) prédit la direction. Si un CNN ne
fait pas nettement mieux que B1, il n'exploite pas la structure spatiale.

Résultat connu (sous-ensemble 1k/300/300) : accuracy 0,387, macro-F1 ~0,31.
B1 n'a pas été recalculé sur le dataset complet.

Utilisation :
    python -m ml.baseline_b1 --csv data/subsets/local_v1.csv --root "$root"
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.baseline import load_data, LABELS


def extract_features(image_path):
    """Transforme une image en vecteur de pixels."""
    with Image.open(image_path) as img:
        img = img.convert("L")  # Niveaux de gris
        img = img.resize((64, 36))  # largeur 64, hauteur 36
        # Valeurs ramenées dans [0, 1]
        pixels = np.asarray(img, dtype=np.float32) / 255.0

    return pixels.flatten()


def run_baseline_b1(csv_path, root_dir):
    """Entraîne B1 sur le train et l'évalue sur la validation."""
    rows = load_data(csv_path)

    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]

    if not train or not val:
        raise ValueError("Données train/val manquantes.")

    # Eviter la fuite entre vidéos
    train_ids = {r["video_id"] for r in train}
    val_ids = {r["video_id"] for r in val}

    if train_ids & val_ids:
        raise ValueError("Même vidéo présente en train et val.")

    # Contrôles de validité des labels
    if set(r["label"] for r in train) - set(LABELS):
        raise ValueError("Labels inconnus dans train.")

    if len(set(r["label"] for r in train)) < 2:
        raise ValueError("Il faut au moins deux classes en train.")

    if set(r["label"] for r in val) - set(LABELS):
        raise ValueError("Labels inconnus dans val.")

    root = Path(root_dir)

    # Matrices de caractéristiques : une ligne par image
    X_train = np.array([
        extract_features(root / r["image_path"]) for r in train
    ])
    y_train = [r["label"] for r in train]

    X_val = np.array([
        extract_features(root / r["image_path"]) for r in val
    ])
    y_val = [r["label"] for r in val]

    # Standardisation (moyenne 0, variance 1 par pixel, apprise sur le train)
    # puis régression logistique ; class_weight="balanced" compense le
    # déséquilibre STRAIGHT / virages.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    print("B1 - Logistic Regression")
    print("Train :", len(train), "images")
    print("Validation :", len(val), "images")
    print("Accuracy :", round(accuracy_score(y_val, predictions), 4))

    print(classification_report(
        y_val, predictions, labels=LABELS, zero_division=0
    ))

    print("Matrice de confusion :")
    print(confusion_matrix(y_val, predictions, labels=LABELS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    run_baseline_b1(args.csv, args.root)
