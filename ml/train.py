
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, f1_score

from ml.dataset import MarioKartDataset, LABEL_TO_ID
import csv

import json
from collections import Counter


# Normalisation ImageNet pour les poids préentraînés
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


ARCHITECTURES = ["resnet18", "efficientnet_b0"]


def create_model(pretrained=True, architecture="resnet18"):
    if architecture == "resnet18":
        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        model = models.resnet18(weights=weights)

        # ResNet18 prédit normalement 1000 classes.
        # On remplace sa dernière couche par 3 sorties.
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, 3)

    elif architecture == "efficientnet_b0":
        weights = (
            models.EfficientNet_B0_Weights.DEFAULT
            if pretrained else None
        )

        model = models.efficientnet_b0(weights=weights)

        # classifier = Dropout(p=0.2) puis Linear(1280, 1000).
        # On garde le Dropout (propre à l'architecture) et on remplace
        # uniquement la couche linéaire par 3 sorties.
        num_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_features, 3)

    else:
        raise ValueError(
            f"Architecture inconnue : {architecture} "
            f"(choix : {ARCHITECTURES})"
        )

    return model


def create_model_from_checkpoint(checkpoint):
    """Reconstruit un modèle statique (poids chargés, sans téléchargement).

    Les anciens checkpoints n'ont pas de clé `architecture` : ils sont
    des ResNet18. Les checkpoints temporels ne sont pas supportés ici.
    """
    architecture = checkpoint.get("architecture", "resnet18")

    if architecture not in ARCHITECTURES:
        raise ValueError(
            f"Architecture non supportée comme modèle statique : "
            f"{architecture}"
        )

    model = create_model(pretrained=False, architecture=architecture)
    model.load_state_dict(checkpoint["model_state"])

    return model


TRAINABLE_LAYERS_CHOICES = ["all", "last-block"]

# Cadence d'extraction des frames (confirmée par P1)
FRAME_RATE_FPS = 5


def detect_horizon(rows):
    """Horizon (en frames) de la cible, déduit du CSV.

    0 = direction à l'instant de l'image (CSV classiques). Pour un CSV
    produit par ml.prepare_future, la colonne `horizon_frames` donne
    l'écart entre l'image d'entrée et la frame dont on prédit le label.
    """
    if not rows or "horizon_frames" not in rows[0]:
        return 0

    horizons = {int(r["horizon_frames"]) for r in rows}

    if len(horizons) != 1:
        raise ValueError(f"Horizons multiples dans le CSV : {horizons}")

    return horizons.pop()


def horizon_metadata(horizon_frames, fps=FRAME_RATE_FPS):
    """Champs à enregistrer dans config.json et dans le checkpoint."""
    return {
        "task": "anticipative" if horizon_frames > 0 else "immediate",
        "horizon_frames": horizon_frames,
        "horizon_seconds": horizon_frames / fps,
        "fps": fps,
    }


def count_trainable_parameters(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def set_trainable_layers(model, strategy):
    """Choisit les couches entraînables du ResNet18 statique.

    all        : tout est entraînable (comportement historique, E0).
    last-block : conv1, bn1, layer1-3 gelés ; layer4 et fc entraînables.
    """
    if strategy == "all":
        for param in model.parameters():
            param.requires_grad = True

    elif strategy == "last-block":
        for param in model.parameters():
            param.requires_grad = False

        for block in (model.layer4, model.fc):
            for param in block.parameters():
                param.requires_grad = True

    else:
        raise ValueError(f"Stratégie inconnue : {strategy}")


def make_optimizer(model, lr):
    """AdamW sur les seuls paramètres entraînables."""
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )


def set_frozen_batchnorm_eval(model):
    """Met en mode eval les BatchNorm dont tous les paramètres sont gelés.

    Une BatchNorm gelée ne doit pas mettre à jour ses statistiques
    (running_mean / running_var) en mode train. Les BatchNorm qui ont
    des paramètres entraînables (ex. layer4 en fine-tuning partiel)
    restent en mode train.
    """
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            params = list(module.parameters(recurse=False))

            if params and not any(p.requires_grad for p in params):
                module.eval()


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    if training:
        # Empêcher la mise à jour des statistiques BatchNorm
        # des couches gelées (par module, pas globalement).
        set_frozen_batchnorm_eval(model)

    total_loss = 0.0
    y_true = []
    y_pred = []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)

            predictions = logits.argmax(dim=1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        ),
    }


def validate_args(args):
    if args.freeze_epochs < 0:
        raise ValueError("freeze-epochs doit être positif ou nul.")

    # Deux stratégies de gel distinctes : ne pas les combiner
    # silencieusement (--freeze-epochs dégèle TOUT le réseau).
    # Ces deux options s'appuient sur la structure de ResNet18
    # (model.fc, model.layer4) : elles n'existent pas pour EfficientNet.
    if args.architecture != "resnet18":
        if args.freeze_epochs > 0:
            raise ValueError(
                "--freeze-epochs est spécifique à ResNet18 "
                f"(incompatible avec --architecture {args.architecture})."
            )

        if args.trainable_layers != "all":
            raise ValueError(
                f"--trainable-layers {args.trainable_layers} est "
                "spécifique à ResNet18 (incompatible avec "
                f"--architecture {args.architecture})."
            )

    if args.trainable_layers != "all" and args.freeze_epochs > 0:
        raise ValueError(
            "--trainable-layers "
            f"{args.trainable_layers} est incompatible avec "
            "--freeze-epochs > 0 (le dégel final réactiverait "
            "toutes les couches)."
        )


def main(args):
    validate_args(args)
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    
    # Prétraitement sans augmentation pour la validation
    val_transform = transforms.Compose([
        transforms.Resize(tuple(args.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    # Prétraitement pour l'entraînement
    if args.augmentation:
        train_transform = transforms.Compose([
            transforms.Resize(tuple(args.input_size)),

            # Simuler des variations modérées d'éclairage
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.10,
            ),

            # Simuler occasionnellement un léger flou
            transforms.RandomApply([
                transforms.GaussianBlur(
                    kernel_size=3,
                    sigma=(0.1, 0.6),
                )
            ], p=0.15),

            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])
    else:
        train_transform = val_transform


    train_dataset = MarioKartDataset(
    csv_path=args.csv,
    root_dir=args.root,
    split="train",
    transform=train_transform,
    )

    val_dataset = MarioKartDataset(
        csv_path=args.csv,
        root_dir=args.root,
        split="val",
        transform=val_transform,
    )

    # Horizon de la cible, déduit du CSV (0 = direction immédiate)
    horizon_frames = detect_horizon(
        train_dataset.rows + val_dataset.rows
    )

    if (
        args.horizon_frames is not None
        and args.horizon_frames != horizon_frames
    ):
        raise ValueError(
            f"--horizon-frames {args.horizon_frames} ne correspond pas "
            f"au CSV (horizon {horizon_frames})."
        )

    horizon_info = horizon_metadata(horizon_frames, args.fps)
    print("Tâche :", horizon_info)

    # Empêcher la présence d'une vidéo dans les deux splits
    train_ids = {
        r["video_id"] for r in train_dataset.rows
    }
    val_ids = {
        r["video_id"] for r in val_dataset.rows
    }
    if train_ids & val_ids:
        raise ValueError(
            "Fuite de données : vidéo présente dans train et val."
        )

    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )


    model = create_model(
        pretrained=not args.no_pretrained,
        architecture=args.architecture,
    ).to(device)

    # Stratégie de fine-tuning ("all" = comportement historique)
    set_trainable_layers(model, args.trainable_layers)

    # Compter les exemples de chaque classe dans le train
    counts = Counter(
        row["label"] for row in train_dataset.rows
    )

    class_names = ["LEFT", "STRAIGHT", "RIGHT"]

    # Vérifier que toutes les classes sont présentes
    if any(counts[name] == 0 for name in class_names):
        raise ValueError(
            "Toutes les classes doivent être présentes dans le train."
        )

    class_weight_values = None

    if args.class_weights:
        total = len(train_dataset)
        num_classes = len(class_names)

        class_weight_values = [
            total / (num_classes * counts[name])
            for name in class_names
        ]

        weights = torch.tensor(
            class_weight_values,
            dtype=torch.float32,
            device=device,
        )

        criterion = nn.CrossEntropyLoss(weight=weights)

        print("Class weights:", dict(zip(class_names, class_weight_values)))

    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = make_optimizer(model, args.lr)

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)


    # Configuration reproductible de l'expérience
    config = {
        "model": args.architecture,
        "architecture": args.architecture,
        "pretrained": not args.no_pretrained,
        "dataset_csv": args.csv,
        "dataset_root": args.root,
        "train_images": len(train_dataset),
        "val_images": len(val_dataset),
        "train_class_distribution": dict(
            Counter(r["label"] for r in train_dataset.rows)
        ),
        "val_class_distribution": dict(
            Counter(r["label"] for r in val_dataset.rows)
        ),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "seed": 42,
        "optimizer": "AdamW",
        "loss": "CrossEntropyLoss",
        "selection_metric": "val_macro_f1",
        "device": str(device),
        "torch_version": torch.__version__,
        "augmentation": args.augmentation,
        "freeze_epochs": args.freeze_epochs,
        "unfrozen_learning_rate": args.lr * 0.1,
        "class_weights": args.class_weights,
        "class_weight_values": class_weight_values,
        "trainable_layers": args.trainable_layers,
        **horizon_info,
    }

    if args.freeze_epochs > 0:
        # Geler le backbone
        for param in model.parameters():
            param.requires_grad = False

        # Seule la dernière couche est entraînable
        for param in model.fc.parameters():
            param.requires_grad = True

        optimizer = torch.optim.AdamW(
            model.fc.parameters(),
            lr=args.lr,
            weight_decay=1e-4,
        )
    else:
        optimizer = make_optimizer(model, args.lr)

    # Nombre de paramètres entraînables au départ (après gel éventuel).
    # La configuration est écrite ici pour inclure cette valeur.
    config["trainable_parameters_at_start"] = (
        count_trainable_parameters(model)
    )

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print("Configuration sauvegardée.")

    best_f1 = -1.0
    epochs_without_improvement = 0
    history = []
    print(
        "Paramètres entraînables au départ :",
        count_trainable_parameters(model)
    )

    for epoch in range(1, args.epochs + 1):

        if args.freeze_epochs > 0 and epoch == args.freeze_epochs + 1:
            print("Déblocage du backbone ResNet18")

            for param in model.parameters():
                param.requires_grad = True
            print(
                "Paramètres entraînables après déblocage :",
                count_trainable_parameters(model)
            )

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.lr * 0.1,
                weight_decay=1e-4,
            )

        train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer
        )

        val_metrics = run_epoch(
            model, val_loader, criterion, device
        )

        # Enregistrer les résultats de l'époque
        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        })

        # Sauvegarder l'historique à chaque époque
        metrics_path = output_dir / "metrics.csv"

        with open(metrics_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=history[0].keys()
            )
            writer.writeheader()
            writer.writerows(history)

        print(f"\nEpoch {epoch}/{args.epochs}")
        print("Train:", train_metrics)
        print("Val:  ", val_metrics)

        # Sauvegarde du meilleur checkpoint
        if val_metrics["macro_f1"] > best_f1 + args.min_delta:
            best_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0

            torch.save({
                "architecture": args.architecture,
                "model_state": model.state_dict(),
                "label_to_id": LABEL_TO_ID,
                "epoch": epoch,
                "val_macro_f1": best_f1,
                "input_size": list(args.input_size),
                "mean": MEAN,
                "std": STD,
                "trainable_layers": args.trainable_layers,
                **horizon_info,
            }, output_dir / "best_model.pt")

            print("Meilleur modèle sauvegardé.")

        else:
            epochs_without_improvement += 1

            print(
                "Époques sans amélioration :",
                epochs_without_improvement,
            )

        # Early stopping
        if epochs_without_improvement >= args.patience:
            print("\nEarly stopping déclenché.")
            break

    print("\nEntraînement terminé.")
    print("Meilleure macro-F1 :", round(best_f1, 4))
    print("Historique :", metrics_path)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default="runs/resnet18")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument(
        "--augmentation",
        action="store_true",
        help="Active la data augmentation sur le train uniquement",
    )
    parser.add_argument(
        "--freeze-epochs",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--architecture",
        choices=ARCHITECTURES,
        default="resnet18",
        help="resnet18 (défaut) ou efficientnet_b0 (poids ImageNet). "
             "--freeze-epochs et --trainable-layers sont réservés "
             "à resnet18.",
    )
    parser.add_argument(
        "--trainable-layers",
        choices=TRAINABLE_LAYERS_CHOICES,
        default="all",
        help="all : tout entraîner (défaut) ; last-block : geler "
             "conv1/bn1/layer1-3, entraîner layer4 et fc. "
             "Incompatible avec --freeze-epochs > 0.",
    )
    parser.add_argument(
        "--horizon-frames",
        type=int,
        default=None,
        help="Garde-fou optionnel : doit coïncider avec la colonne "
             "horizon_frames du CSV (0 pour un CSV sans horizon). "
             "L'horizon enregistré est toujours celui du CSV.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=FRAME_RATE_FPS,
        help="Cadence des frames (5 FPS confirmé), enregistrée dans "
             "config.json et le checkpoint.",
    )
    parser.add_argument(
        "--class-weights",
        action="store_true",
        help="Pondérer la CrossEntropyLoss selon les classes du train",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        default=[224, 224],
        metavar=("HEIGHT", "WIDTH"),
    )

    main(parser.parse_args())
