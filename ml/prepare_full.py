"""Génère le CSV du dataset complet (data/subsets/full_v1*.csv).

Rôle : transformer `labels.csv` (fichier de référence choisi, colonnes video,
piste, image, angle, label) en un CSV propre `image_path,label,split,video_id,
piste` utilisable par tous les loaders. Les images ne sont pas copiées : le CSV
référence leurs chemins relatifs à la racine du dataset.

Décisions encodées ici :
  * mapping des labels : gauche -> LEFT, tout_droit -> STRAIGHT,
    droite -> RIGHT ; les autres valeurs (ex. « ambigu ») sont exclues ;
  * split FIXE PAR VIDÉO (jamais frame par frame, pour éviter la fuite de
    scènes quasi identiques) : mushroom/flower/star = train,
    special = val, egg = test ;
  * contrôle de l'existence des fichiers image et des doublons.

La version actuelle écrit toujours la colonne `piste` (circuit). Le fichier
`full_v1.csv` existant a été généré AVANT l'ajout de cette colonne et n'en
contient donc pas ; `full_v1_temporal.csv` (même lignes, même split, plus
`piste`) est celui qu'exigent les datasets temporels et anticipatifs.

Utilisation :
    python -m ml.prepare_full --source "$root\\labels.csv" --root "$root" \
      --out data/subsets/full_v1.csv
"""
import argparse
import csv
from collections import Counter
from pathlib import Path


# Valeurs de labels du fichier source -> classes du projet
LABEL_MAP = {
    "gauche": "LEFT",
    "tout_droit": "STRAIGHT",
    "droite": "RIGHT",
}

# Répartition des 5 vidéos (compilations de ghost runs) en splits
SPLITS = {
    "ghosts_mushroom_cup": "train",
    "ghosts_flower_cup": "train",
    "ghosts_star_cup": "train",
    "ghosts_special_cup": "val",
    "ghosts_egg_cup": "test",

}


def resolve_image(root, video, image_value):
    """Trouve le fichier image et renvoie son chemin relatif à `root`.

    Le CSV source n'est pas toujours cohérent sur l'emplacement des images :
    on essaie plusieurs conventions avant d'abandonner.
    """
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
    """Lit le CSV source, filtre, affecte les splits et écrit le CSV final."""
    root = Path(args.root).resolve()
    output = Path(args.out)

    # utf-8-sig : tolère un éventuel BOM ajouté par Excel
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
            "image_path": image_path.as_posix(),  # séparateurs « / »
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

    # Récapitulatif : effectifs par split puis par classe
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
