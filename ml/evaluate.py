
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
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
            args.checkpoint,
            map_location=device,
            weights_only=True,
        )
    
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
        split="val",
        transform=transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    # Pas besoin de télécharger les poids préentraînés :
    # le checkpoint contient les paramètres du modèle.
    model = create_model_from_checkpoint(checkpoint).to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)

            logits = model(images)
            predictions = logits.argmax(dim=1)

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

    main(parser.parse_args())
