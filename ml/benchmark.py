
import argparse
import math
import statistics
import time

import torch
from PIL import Image

from ml.predict import MarioKartPredictor


def synchronize(device):
    """Attendre la fin des opérations GPU."""
    if device == "cuda":
        torch.cuda.synchronize()


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)

    # Mesurer le chargement initial du modèle
    start = time.perf_counter()

    predictor = MarioKartPredictor(
        checkpoint_path=args.checkpoint,
        device=device,
    )

    synchronize(device)
    loading_time = time.perf_counter() - start

    print(f"Chargement : {loading_time:.3f} s")

    # Charger l'image une seule fois
    with Image.open(args.image) as img:
        image = img.convert("RGB")

    image.load()

    # Warm-up : stabiliser les premières prédictions
    for _ in range(20):
        predictor.predict(image, timestamp_s=0.0)

    synchronize(device)

    durations_ms = []

    for i in range(args.runs):
        synchronize(device)
        start = time.perf_counter()

        result = predictor.predict(
            image,
            timestamp_s=i / 30.0,
        )

        # Important : les opérations CUDA sont asynchrones
        synchronize(device)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        durations_ms.append(elapsed_ms)

    sorted_times = sorted(durations_ms)

    median_ms = statistics.median(durations_ms)
    mean_ms = statistics.mean(durations_ms)

    p95_index = math.ceil(0.95 * len(sorted_times)) - 1
    p95_ms = sorted_times[p95_index]

    print("\n=== BENCHMARK RESNET18 ===")
    print(f"Prédictions : {args.runs}")
    print(f"Moyenne     : {mean_ms:.2f} ms")
    print(f"Médiane     : {median_ms:.2f} ms")
    print(f"P95         : {p95_ms:.2f} ms")
    print(f"Min         : {min(durations_ms):.2f} ms")
    print(f"Max         : {max(durations_ms):.2f} ms")

    print(
        f"Débit théorique : {1000 / median_ms:.1f} FPS"
    )

    print("\nDernière prédiction :", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--runs", type=int, default=100)

    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs doit être supérieur à 0")

    main(args)
