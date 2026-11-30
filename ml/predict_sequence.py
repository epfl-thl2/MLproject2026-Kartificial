"""Prédictions du modèle statique sur une séquence de frames ordonnées.

Rôle : passer un dossier de frames consécutives dans `MarioKartPredictor` et
exporter (1) un fichier JSONL au format exact attendu par P3 (une ligne =
5 champs : timestamp_s, left, straight, right, checkpoint) et (2) un CSV
d'analyse (indice, chemin, scores, classe argmax). Il sert à observer la
stabilité des prédictions dans le temps (oscillations, changements de classe).

Les frames sont triées par leur suffixe numérique ; le temps relatif est
(indice - premier indice) / fps, donc `--fps` doit être la vraie cadence
d'extraction (5 FPS confirmé). Aucun lissage n'est appliqué ici : le filtrage
temporel des instructions relève du Decision Engine de P3.

Utilisation :
    python -m ml.predict_sequence --checkpoint runs/full_v1_baseline/best_model.pt \
      --frames-dir "$root\\images\\ghosts_special_cup" --fps 5 --limit 150 \
      --out runs/sequence/special_cup.jsonl
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image

from ml.predict import MarioKartPredictor


# Extensions d'image acceptées dans le dossier de frames
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def frame_index(path):
    """Récupère l'indice numérique à la fin du nom."""
    match = re.search(r"(\d+)$", path.stem)

    if match is None:
        raise ValueError(
            f"Nom sans indice numérique : {path.name}"
        )

    return int(match.group(1))


def main(args):
    """Prédit sur la tranche de frames choisie et exporte JSONL + CSV."""
    # Validation des arguments numériques
    if args.fps <= 0:
        raise ValueError("--fps doit être positif")
    if args.start < 0 or args.limit <= 0:
        raise ValueError("start et limit invalides")
    if args.step <= 0:
        raise ValueError("--step doit être positif")

    frames_dir = Path(args.frames_dir)

    # Récupérer les images dans l'ordre chronologique
    # (tri numérique : 2 avant 10, contrairement au tri alphabétique)
    frames = sorted(
        [
            p for p in frames_dir.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        ],
        key=frame_index,
    )

    if not frames:
        raise ValueError("Aucune image trouvée")

    # Tranche [start, start + limit*step) avec un pas de `step` frames
    frames = frames[
        args.start:args.start + args.limit * args.step:args.step
    ]

    if not frames:
        raise ValueError("Séquence sélectionnée vide")

    print("Images sélectionnées :", len(frames))

    # Charger le modèle une seule fois
    predictor = MarioKartPredictor(
        checkpoint_path=args.checkpoint,
        checkpoint_id=args.checkpoint_id,
    )

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Le CSV d'analyse est écrit à côté du JSONL (même nom, extension .csv)
    review_path = output.with_suffix(".csv")

    results = []
    review_rows = []

    first_index = frame_index(frames[0])

    for position, image_path in enumerate(frames):
        index = frame_index(image_path)

        # Temps relatif basé sur les indices des images.
        # --fps doit correspondre à leur cadence d'extraction.
        timestamp_s = (index - first_index) / args.fps

        with Image.open(image_path) as img:
            result = predictor.predict(
                image=img,
                timestamp_s=timestamp_s,
                video=image_path.parent.name,
            )

        results.append(result)

        scores = {
            "LEFT": result["left"],
            "STRAIGHT": result["straight"],
            "RIGHT": result["right"],
        }

        # Classe prédite = score maximal
        predicted_label = max(scores, key=scores.get)

        review_rows.append({
            "frame_index": index,
            "image_path": str(image_path),
            "timestamp_s": timestamp_s,
            "left": result["left"],
            "straight": result["straight"],
            "right": result["right"],
            "predicted_label": predicted_label,
        })

        if (position + 1) % 25 == 0:
            print(
                f"Frames traitées : {position + 1}/{len(frames)}"
            )

    # Format JSON demandé par P3 : 5 champs exactement
    with open(output, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")

    # CSV pour notre analyse
    with open(review_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=review_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(review_rows)

    labels = [r["predicted_label"] for r in review_rows]

    # Un changement de classe n'est pas forcément une erreur : à comparer
    # aux vrais labels avant toute conclusion sur la stabilité.
    changes = sum(
        labels[i] != labels[i - 1]
        for i in range(1, len(labels))
    )

    print("\n=== RÉSULTATS ===")
    print("Distribution :", dict(Counter(labels)))
    print("Changements de direction :", changes)
    print("JSONL :", output)
    print("CSV :", review_path)

    print("\nPremières prédictions :")
    for result in results[:5]:
        print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument(
        "--checkpoint-id",
        default="resnet18-v1",
    )
    parser.add_argument(
        "--out",
        default="runs/sequence/predictions.jsonl",
    )

    main(parser.parse_args())
