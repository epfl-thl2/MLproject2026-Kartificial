"""Evaluate one fixed label order on authorized historical validation data."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image

from .model import CLASSES, D3


def metrics(expected, predicted):
    matrix = [[0] * 3 for _ in CLASSES]
    for target, prediction in zip(expected, predicted, strict=True):
        matrix[CLASSES.index(target)][CLASSES.index(prediction)] += 1
    total = sum(map(sum, matrix))
    if total == 0:
        raise ValueError("Evaluation set is empty")
    correct = sum(matrix[i][i] for i in range(3))
    support = list(map(sum, matrix))
    counts = [sum(column) for column in zip(*matrix)]
    per_class = {
        name: {"support": support[i], "precision": matrix[i][i]/counts[i] if counts[i] else 0.,
               "recall": matrix[i][i]/support[i] if support[i] else 0.,
               "f1": 2*matrix[i][i]/(support[i]+counts[i]) if support[i]+counts[i] else 0.}
        for i, name in enumerate(CLASSES)
    }
    return {"n": total, "correct": correct, "accuracy": correct/total,
            "macro_f1": sum(row["f1"] for row in per_class.values())/3, "class_order": list(CLASSES),
            "confusion": matrix, "per_class": per_class,
            "false_turns": matrix[1][0]+matrix[1][2], "missed_turns": matrix[0][1]+matrix[2][1],
            "opposite_turns": matrix[0][2]+matrix[2][0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--archived-predictions", action="store_true")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    model = None if args.archived_predictions else D3.load(device=args.device, assets_dir=args.assets_dir)
    target, predicted = [], []
    for row in rows:
        if row.get("split", "val") != "val":
            raise ValueError("Use only authorized historical validation rows.")
        if model is None:
            target.append(row["p1_label"])
            predicted.append(row["prediction"] if "prediction" in row else row["d3_prediction"])
        else:
            if args.dataset_root is None:
                parser.error("--dataset-root is required to evaluate images")
            with Image.open(args.dataset_root / row["image_path"]) as image:
                result = model.predict(image, source=row["source"].casefold(), geometry="crop")
            target.append(row["label"])
            predicted.append(result["label"])
    print(json.dumps(metrics(target, predicted), indent=2))


if __name__ == "__main__":
    main()
