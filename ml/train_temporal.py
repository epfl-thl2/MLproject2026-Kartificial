
import argparse
import csv
import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from ml.dataset import LABEL_TO_ID
from ml.sequence_dataset import MarioKartSequenceDataset
from ml.temporal_model import TemporalResNet18
from ml.train import run_epoch, MEAN, STD


def main(args):

    # 1. Reproductibilité
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. Transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    # 3. Datasets temporels
    train_dataset = MarioKartSequenceDataset(
        csv_path=args.csv,
        root_dir=args.root,
        split="train",
        sequence_length=args.sequence_length,
        transform=transform,
        frame_stride=args.frame_stride,
    )

    val_dataset = MarioKartSequenceDataset(
        csv_path=args.csv,
        root_dir=args.root,
        split="val",
        sequence_length=args.sequence_length,
        transform=transform,
        frame_stride=args.frame_stride,
    )

    # 4. DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    # 5. Modèle temporel
    model = TemporalResNet18(
        sequence_length=args.sequence_length,
        pretrained=not args.no_pretrained,
        hidden_dim=256,
        dropout=0.3,
    ).to(device)

    print(
        "Paramètres entraînables :",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    # 6. Loss et optimiseur
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    # 7. Configuration de l'expérience
    config = {
        "model": "temporal_resnet18",
        "pretrained": not args.no_pretrained,
        "dataset_csv": args.csv,
        "dataset_root": args.root,
        "sequence_length": args.sequence_length,
        "input_size": [224, 224],
        "hidden_dim": 256,
        "dropout": 0.3,
        "train_sequences": len(train_dataset),
        "val_sequences": len(val_dataset),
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
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "loss": "CrossEntropyLoss",
        "selection_metric": "val_macro_f1",
        "seed": 42,
        "device": str(device),
        "num_workers": args.num_workers,
        "torch_version": str(torch.__version__),
        "frame_stride": args.frame_stride,
    }

    with open(
        output_dir / "config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(config, f, indent=2)

    # 8. Boucle d'entraînement
    best_f1 = -1.0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
        )

        print(f"\nEpoch {epoch}/{args.epochs}")
        print("Train:", train_metrics)
        print("Val:  ", val_metrics)

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        })

        # 9. Sauvegarder les métriques
        with open(
            output_dir / "metrics.csv",
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=history[0].keys(),
            )
            writer.writeheader()
            writer.writerows(history)

        # 10. Sauvegarder le meilleur modèle
        val_f1 = val_metrics["macro_f1"]

        if val_f1 > best_f1 + args.min_delta:

            best_f1 = val_f1
            epochs_without_improvement = 0

            torch.save({
                "architecture": "temporal_resnet18",
                "model_state": model.state_dict(),
                "label_to_id": LABEL_TO_ID,
                "epoch": epoch,
                "val_macro_f1": best_f1,
                "sequence_length": args.sequence_length,
                "hidden_dim": 256,
                "dropout": 0.3,
                "input_size": [224, 224],
                "mean": MEAN,
                "std": STD,
                "frame_stride": args.frame_stride,
            }, output_dir / "best_model.pt")

            print("Meilleur modèle sauvegardé.")

        else:
            epochs_without_improvement += 1

            print(
                "Époques sans amélioration :",
                epochs_without_improvement,
            )

            if epochs_without_improvement >= args.patience:
                print("\nEarly stopping déclenché.")
                break

    print("\nEntraînement terminé.")
    print(f"Meilleure macro-F1 : {best_f1:.4f}")
    print("Historique :", output_dir / "metrics.csv")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--sequence-length", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
    )

    main(parser.parse_args())
