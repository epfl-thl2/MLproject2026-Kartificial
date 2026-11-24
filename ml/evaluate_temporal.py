"""Évaluation appariée d'un modèle temporel contre E0 (même cibles).

Charge un checkpoint temporel (E6/E7) et un checkpoint statique de référence
(E0), vérifie que leur prétraitement est identique (input_size, mean, std,
label_to_id), puis évalue les DEUX sur exactement les mêmes frames cibles de
validation : le modèle temporel reçoit la fenêtre de T frames, E0 reçoit
uniquement la dernière frame (la cible). Affiche, pour chacun, accuracy,
macro-F1, rapport par classe et matrice de confusion.

Le stride est lu dans le checkpoint, sinon dans `config.json` du même dossier
(E7 a été entraîné avant que le stride soit sauvegardé dans le .pt), sinon 1
(E6). Pour comparer plus de deux modèles sur les mêmes cibles (E0/E6/E7),
utiliser `ml.compare_temporal`.

Utilisation :
    python -m ml.evaluate_temporal --csv data/subsets/full_v1_temporal.csv \
      --root "$root" --checkpoint runs/full_v1_temporal/best_model.pt \
      --baseline runs/full_v1_baseline/best_model.pt
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from ml.sequence_dataset import MarioKartSequenceDataset
from ml.temporal_model import TemporalResNet18
from ml.train import create_model_from_checkpoint, MEAN, STD


CLASSES = ["LEFT", "STRAIGHT", "RIGHT"]


def get_frame_stride(checkpoint, checkpoint_path):
    """Stride du checkpoint temporel.

    Ordre de priorité : clé du checkpoint (E7 et suivants), puis
    config.json du même dossier (E7 a été entraîné avant que le stride
    soit sauvegardé dans le .pt), puis 1 (E6, stride implicite).
    """
    if "frame_stride" in checkpoint:
        return checkpoint["frame_stride"]

    config_path = Path(checkpoint_path).parent / "config.json"

    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            stride = json.load(f).get("frame_stride")

        if stride is not None:
            print(f"frame_stride={stride} lu dans {config_path}")
            return stride

    print("frame_stride absent : stride 1 supposé (ancien checkpoint)")
    return 1


def report(name, targets, predictions):
    """Affiche accuracy, macro-F1, rapport par classe et matrice de confusion."""

    print(f"\n=== {name} ===")

    print("Accuracy :", accuracy_score(targets, predictions))

    print(
        "Macro-F1 :",
        f1_score(
            targets,
            predictions,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        )
    )

    print("\nRapport de classification :")

    print(classification_report(
        targets,
        predictions,
        labels=[0, 1, 2],
        target_names=CLASSES,
        zero_division=0,
    ))

    print("Matrice de confusion :")

    print(confusion_matrix(
        targets,
        predictions,
        labels=[0, 1, 2],
    ))


def main(args):
    """Évalue le modèle temporel et E0 sur les mêmes cibles de validation."""

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device :", device)

    # 1. Charger les deux checkpoints
    temporal_checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )

    baseline_checkpoint = torch.load(
        args.baseline,
        map_location=device,
        weights_only=True,
    )

    # Vérifier que le prétraitement est identique
    for key in ["input_size", "mean", "std", "label_to_id"]:
        if temporal_checkpoint[key] != baseline_checkpoint[key]:
            raise ValueError(
                f"Configurations incompatibles : {key}"
            )

    # 2. Créer le dataset temporel
    transform = transforms.Compose([
        transforms.Resize(
            tuple(temporal_checkpoint["input_size"])
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=temporal_checkpoint["mean"],
            std=temporal_checkpoint["std"],
        ),
    ])

    frame_stride = get_frame_stride(
        temporal_checkpoint, args.checkpoint
    )

    dataset = MarioKartSequenceDataset(
        csv_path=args.csv,
        root_dir=args.root,
        split="val",  # jamais "test" pour la sélection de modèles
        sequence_length=temporal_checkpoint["sequence_length"],
        transform=transform,
        frame_stride=frame_stride,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=device.type == "cuda",
    )

    # 3. Reconstruire E6
    # (pretrained=False : les poids viennent du checkpoint, pas d'ImageNet)
    temporal_model = TemporalResNet18(
        sequence_length=temporal_checkpoint["sequence_length"],
        pretrained=False,
        hidden_dim=temporal_checkpoint["hidden_dim"],
        dropout=temporal_checkpoint["dropout"],
    )

    temporal_model.load_state_dict(
        temporal_checkpoint["model_state"]
    )

    temporal_model.to(device)
    temporal_model.eval()

    # 4. Reconstruire E0
    baseline_model = create_model_from_checkpoint(baseline_checkpoint)

    baseline_model.to(device)
    baseline_model.eval()

    targets = []
    temporal_predictions = []
    baseline_predictions = []

    # 5. Évaluer les deux modèles
    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)

            # E6 reçoit les trois frames
            temporal_logits = temporal_model(images)

            # E0 reçoit uniquement la dernière frame
            # (images : [B,T,C,H,W] -> la frame cible est l'indice -1)
            baseline_logits = baseline_model(
                images[:, -1]
            )

            temporal_predictions.extend(
                temporal_logits.argmax(dim=1).cpu().tolist()
            )

            baseline_predictions.extend(
                baseline_logits.argmax(dim=1).cpu().tolist()
            )

            targets.extend(labels.tolist())

    # 6. Afficher les résultats
    print("\nNombre de cibles :", len(targets))

    print(
        "Checkpoint temporel :",
        temporal_checkpoint["epoch"]
    )

    report(
        "E0 - ResNet18 statique",
        targets,
        baseline_predictions,
    )

    report(
        f"ResNet18 temporel (stride {frame_stride})",
        targets,
        temporal_predictions,
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--batch-size", type=int, default=32)

    main(parser.parse_args())
