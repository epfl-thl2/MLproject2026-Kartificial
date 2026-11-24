
import argparse
import csv
from collections import Counter
from pathlib import Path


LABEL_MAP = {
    "gauche": "LEFT",
    "tout_droit": "STRAIGHT",
    "droite": "RIGHT",
}

SPLITS = {
    "ghosts_mushroom_cup": "train",
    "ghosts_flower_cup": "train",
    "ghosts_star_cup": "train",
    "ghosts_special_cup": "val",
    "ghosts_egg_cup": "test",
    
}


def resolve_image(root, video, image_value):
    path = Path(image_value)

    candidates = (
        [path] if path.is_absolute() else [
            root / path,
            root / "images" / path,
            root / "images" / video / path.name,
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve().relative_to(root.resolve())

    raise FileNotFoundError(
        f"Image introuvable : {image_value} ({video})"
    )


def main(args):
    root = Path(args.root).resolve()
    output = Path(args.out)

    with open(args.source, newline="", encoding="utf-8-sig") as f:
        source_rows = list(csv.DictReader(f))

    rows = []
    seen = set()

    for row in source_rows:
        label = LABEL_MAP.get(row["label"].strip().lower())

        # Exclure les labels ambigus
        if label is None:
            continue

        video = Path(row["video"].strip()).stem

        if video not in SPLITS:
            raise ValueError(f"Vidéo inconnue : {video}")

        image_path = resolve_image(
            root,
            video,
            row["image"].strip(),
        )

        # Éviter les doublons d'images
        if image_path in seen:
            raise ValueError(f"Image dupliquée : {image_path}")

        seen.add(image_path)

        rows.append({
            "image_path": image_path.as_posix(),
            "label": label,
            "split": SPLITS[video],
            "video_id": video,
            "piste": row["piste"].strip(),
        })

    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path", "label", "split", "video_id", "piste",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Total :", len(rows))
    print("Splits :", dict(Counter(r["split"] for r in rows)))

    for split in ("train", "val", "test"):
        counts = Counter(
            r["label"] for r in rows if r["split"] == split
        )
        print(f"{split} :", dict(counts))

    print("CSV :", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument(
        "--out",
        default="data/subsets/full_v1.csv",
    )
    main(parser.parse_args())
