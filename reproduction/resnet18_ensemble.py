"""Evaluate the four historical hard-label ResNet18 members with mirror TTA."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ml.d3.evaluate import metrics
from ml.d3.model import CLASSES
from ml.dataset import MarioKartDataset
from ml.predict import MarioKartPredictor


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    predictors = [
        MarioKartPredictor(args.models / f"spatial-v3-seed{seed}.pt", device=args.device)
        for seed in (42, 43, 44, 45)
    ]
    reference = predictors[0]
    dataset = MarioKartDataset(args.csv, args.dataset_root, split="val",
                               transform=reference.transform, mask_kart=reference.mask_kart)
    expected, predicted = [], []
    for images, labels in DataLoader(dataset, batch_size=32):
        images = images.to(args.device)
        mirrored = images.flip(-1)
        scores = []
        for predictor in predictors:
            order = [predictor.label_to_id[label] for label in CLASSES]
            scores.append(predictor.model(images).softmax(-1)[:, order])
            scores.append(predictor.model(mirrored).softmax(-1)[:, order[::-1]])
        predicted.extend(torch.stack(scores).mean(dim=0).argmax(dim=-1).tolist())
        expected.extend(labels.tolist())
    print(json.dumps(metrics([CLASSES[i] for i in expected], [CLASSES[i] for i in predicted]), indent=2))


if __name__ == "__main__":
    main()
