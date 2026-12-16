"""Évaluation d'un checkpoint statique sur le split de VALIDATION.

Charge un checkpoint (ResNet18 ou EfficientNet-B0), applique le
prétraitement sauvegardé dedans (taille, moyenne, écart-type ; valeurs par
défaut pour les anciens checkpoints) et affiche : accuracy, macro-F1, rapport
de classification (precision/recall/F1 par classe), matrice de confusion
(lignes = vrais labels, colonnes = prédictions ; ordre LEFT, STRAIGHT, RIGHT)
et dix exemples d'erreurs.

Il affiche aussi l'architecture et l'horizon du modèle et du CSV, avec un
avertissement s'ils diffèrent (ex. un modèle anticipatif évalué sur un CSV de
labels immédiats), pour ne pas confondre les deux tâches.

Le split évalué est volontairement fixé à "val" : le test n'est jamais utilisé
pour comparer des modèles. Pour des comparaisons appariées (mêmes cibles) ou
anticipatives, voir `compare_temporal` et `evaluate_future`.

Utilisation :
    python -m ml.evaluate --csv data/subsets/full_v1.csv --root "$root" \
      --checkpoint runs/full_v1_baseline/best_model.pt
"""
import argparse

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from ml.dataset import MarioKartDataset
from ml.train import (
    create_model_from_checkpoint,
    detect_horizon,
    MEAN,
    STD,
)


def main(args):
    """Évalue le checkpoint `args.checkpoint` sur la validation du CSV."""
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
            args.checkpoint,
            map_location=device,
            weights_only=True,
        )

    # La taille d'entrée vient du checkpoint (le checkpoint doit être chargé
    # AVANT de lire cette valeur) ; anciens checkpoints : 224 x 224.
    input_size = tuple(
        checkpoint.get("input_size", [224, 224])
    )

    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=checkpoint.get("mean", MEAN),
            std=checkpoint.get("std", STD),
        ),
    ])

    dataset = MarioKartDataset(
        csv_path=args.csv,
        root_dir=args.root,
        split="val",  # jamais "test" pour la sélection de modèles
        transform=transform,
        mask_kart=checkpoint.get("mask_kart", False),
    )

    loader = DataLoader(
        dataset,
        batch_size=getattr(args, "batch_size", 16),
        shuffle=False,
        num_workers=0,
    )

    # Pas besoin de télécharger les poids préentraînés :
    # le checkpoint contient les paramètres du modèle.
    model = create_model_from_checkpoint(checkpoint).to(device)
    model.eval()

    y_true = []
    y_pred = []

    # inference_mode : pas de gradient ni d'apprentissage sur la validation
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)

            logits = model(images)
            predictions = logits.softmax(dim=1).argmax(dim=1)

            y_true.extend(labels.tolist())
            y_pred.extend(predictions.cpu().tolist())

    class_names = ["LEFT", "STRAIGHT", "RIGHT"]

    print("Checkpoint époque :", checkpoint["epoch"])
    print("Architecture :", checkpoint.get("architecture", "resnet18"))

    # Éviter de confondre modèle immédiat et modèle anticipatif
    model_horizon = checkpoint.get("horizon_frames", 0)
    csv_horizon = detect_horizon(dataset.rows)
    print(
        f"Horizon du modèle : {model_horizon} frames | "
        f"horizon du CSV : {csv_horizon} frames"
    )

    if model_horizon != csv_horizon:
        print(
            "ATTENTION : l'horizon du modèle et celui du CSV diffèrent ; "
            "ces métriques ne sont pas celles de la tâche d'entraînement."
        )
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Macro-F1 :", f1_score(
        y_true, y_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
    ))

    print("\nRapport de classification :")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=class_names,
        zero_division=0,
    ))

    print("Matrice de confusion :")
    print(confusion_matrix(
        y_true, y_pred, labels=[0, 1, 2]
    ))

    # Les dix premières erreurs (ordre du CSV) pour inspection visuelle
    print("\nExemples d'erreurs :")
    count = 0

    for row, truth, pred in zip(
        dataset.rows, y_true, y_pred
    ):
        if truth != pred:
            print(
                row["image_path"],
                "Vrai:", class_names[truth],
                "Prédit:", class_names[pred],
            )
            count += 1

            if count == 10:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=16)

    main(parser.parse_args())
