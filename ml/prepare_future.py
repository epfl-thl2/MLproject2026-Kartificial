"""Génère un CSV pour la prédiction anticipative.

Pour une image d'indice i, l'entrée reste l'image i ; la cible (colonne
`label`) est le label de l'image i + horizon_frames. Le label actuel est
conservé dans `current_label`. Les CSV existants ne sont jamais modifiés.

Garanties :
  * toutes les frames i..i+h existent (aucun trou) ;
  * i et i+h appartiennent au même (split, video_id, piste) ;
  * `image_path` désigne toujours la frame i : l'image i+h n'est référencée
    que dans les colonnes de traçabilité (`target_*`), jamais comme entrée ;
  * seuls les splits train et val sont traités (test refusé).

Colonnes de sortie :
  image_path, label (= label futur), split, video_id, piste,
  current_label, frame_index, target_frame_index, target_image_path,
  horizon_frames

Exemple (5 FPS : 2 frames = 0,4 s ; 5 frames = 1 s) :
    python -m ml.prepare_future --horizon-frames 5
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from ml.dataset import LABEL_TO_ID
from ml.sequence_dataset import MarioKartSequenceDataset

DEFAULT_SOURCE = "data/subsets/full_v1_temporal.csv"
ALLOWED_SPLITS = ("train", "val")
CLASSES = ["LEFT", "STRAIGHT", "RIGHT"]
EXTRA_COLUMNS = [
    "current_label",
    "frame_index",
    "target_frame_index",
    "target_image_path",
    "horizon_frames",
]


def frame_index(image_path):
    """Indice de frame (suffixe numérique du nom de fichier)."""
    return MarioKartSequenceDataset.frame_index(image_path)


def check_splits(splits):
    """Refuse tout split autre que train/val (le test reste intact)."""
    for split in splits:
        if split not in ALLOWED_SPLITS:
            raise ValueError(
                f"Split '{split}' interdit : seuls {ALLOWED_SPLITS} "
                "sont autorisés (le test ne sert pas à la sélection)."
            )


def read_source(csv_path, splits):
    """Lit le CSV source ; renvoie les lignes des splits demandés.

    Vérifie sur TOUTES les lignes (ids seulement, rien n'est conservé
    pour les autres splits) qu'une vidéo n'appartient qu'à un split.
    """
    video_split = {}
    rows = []

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames

        for row in reader:
            known = video_split.setdefault(row["video_id"], row["split"])

            if known != row["split"]:
                raise ValueError(
                    f"Vidéo {row['video_id']} présente dans deux "
                    f"splits : {known} et {row['split']}"
                )

            if row["split"] in splits:
                rows.append(row)

    return rows, fieldnames


def group_rows(rows):
    """{(split, video_id, piste): {indice: ligne}} avec contrôles."""
    groups = defaultdict(dict)

    for row in rows:
        if not row["piste"]:
            raise ValueError("Circuit manquant")

        if row["label"] not in LABEL_TO_ID:
            raise ValueError(f"Label inconnu : {row['label']}")

        key = (row["split"], row["video_id"], row["piste"])
        index = frame_index(row["image_path"])

        if index in groups[key]:
            raise ValueError(f"Frame dupliquée : {key}, {index}")

        groups[key][index] = row

    return groups


def generate_future_rows(rows, horizon):
    """Construit les lignes anticipatives. Renvoie (lignes, comptes)."""
    if horizon < 1:
        raise ValueError("horizon-frames doit être >= 1")

    groups = group_rows(rows)
    out = []
    dropped = Counter()

    for key in sorted(groups):
        frames = groups[key]
        last = max(frames)

        for i in sorted(frames):
            target = i + horizon

            if target > last:
                dropped[(key[0], "fin_de_circuit")] += 1
                continue

            # Toutes les frames de i à i+h doivent exister (pas de trou)
            if any(j not in frames for j in range(i, target + 1)):
                dropped[(key[0], "trou")] += 1
                continue

            now, future = frames[i], frames[target]

            out.append({
                "image_path": now["image_path"],
                "label": future["label"],
                "split": now["split"],
                "video_id": now["video_id"],
                "piste": now["piste"],
                "current_label": now["label"],
                "frame_index": i,
                "target_frame_index": target,
                "target_image_path": future["image_path"],
                "horizon_frames": horizon,
            })

    return out, dropped


def verify_future_rows(out_rows, source_rows, horizon):
    """Re-vérification indépendante des lignes générées."""
    lookup = {
        (r["split"], r["video_id"], r["piste"], frame_index(r["image_path"])):
        r for r in source_rows
    }

    for row in out_rows:
        split, video, piste = row["split"], row["video_id"], row["piste"]
        i, t = int(row["frame_index"]), int(row["target_frame_index"])

        if t != i + horizon or t <= i:
            raise ValueError(f"Cible incohérente : {row}")

        if int(row["horizon_frames"]) != horizon:
            raise ValueError(f"Horizon incohérent : {row}")

        # L'entrée est bien la frame i, jamais la frame future
        if frame_index(row["image_path"]) != i:
            raise ValueError(f"Entrée différente de la frame i : {row}")

        if row["image_path"] == row["target_image_path"]:
            raise ValueError(f"Entrée = cible : {row}")

        for j in range(i, t + 1):
            if (split, video, piste, j) not in lookup:
                raise ValueError(
                    f"Frame {j} absente ou hors circuit/split : {row}"
                )

        if lookup[(split, video, piste, i)]["label"] != row["current_label"]:
            raise ValueError(f"current_label incorrect : {row}")

        future = lookup[(split, video, piste, t)]

        if future["label"] != row["label"]:
            raise ValueError(f"Label futur incorrect : {row}")

        if future["image_path"] != row["target_image_path"]:
            raise ValueError(f"target_image_path incorrect : {row}")


def compute_stats(source_rows, out_rows, dropped, horizon):
    """Statistiques par split : effectifs conservés/rejetés, distributions des
    labels actuel et cible, taux de changement (global et par classe) et
    matrice de transition actuel -> futur."""
    stats = {"horizon_frames": horizon, "splits": {}}

    for split in sorted({r["split"] for r in source_rows}):
        kept = [r for r in out_rows if r["split"] == split]
        original = [r for r in source_rows if r["split"] == split]
        changed = [r for r in kept if r["label"] != r["current_label"]]

        transitions = Counter(
            (r["current_label"], r["label"]) for r in kept
        )
        per_class = {}

        for c in CLASSES:
            n = sum(1 for r in kept if r["current_label"] == c)
            k = sum(
                1 for r in changed if r["current_label"] == c
            )
            per_class[c] = {
                "n": n,
                "changed": k,
                "change_rate": k / n if n else None,
            }

        stats["splits"][split] = {
            "input_rows": len(original),
            "kept": len(kept),
            "dropped_end_of_track": dropped[(split, "fin_de_circuit")],
            "dropped_gap": dropped[(split, "trou")],
            "current_label_distribution": dict(
                Counter(r["current_label"] for r in kept)
            ),
            "target_label_distribution": dict(
                Counter(r["label"] for r in kept)
            ),
            "changed": len(changed),
            "change_rate": len(changed) / len(kept) if kept else None,
            "change_rate_by_current_class": per_class,
            "transition_matrix_current_to_future": [
                [transitions[(a, b)] for b in CLASSES] for a in CLASSES
            ],
        }

    return stats


def print_stats(stats):
    """Affiche les statistiques calculées par `compute_stats`."""
    h = stats["horizon_frames"]
    print(f"\n=== Horizon {h} frames ({h / 5:.1f} s à 5 FPS) ===")

    for split, s in stats["splits"].items():
        print(f"\n[{split}] entrée={s['input_rows']}  conservées={s['kept']}"
              f"  rejetées: fin de circuit={s['dropped_end_of_track']},"
              f" trou={s['dropped_gap']}")
        print("  label actuel :", s["current_label_distribution"])
        print("  label cible  :", s["target_label_distribution"])
        print(f"  labels qui changent : {s['changed']} "
              f"({100 * s['change_rate']:.2f} %)")

        for c, v in s["change_rate_by_current_class"].items():
            rate = "n/a" if v["change_rate"] is None \
                else f"{100 * v['change_rate']:.2f} %"
            print(f"    depuis {c:<9}: {v['changed']}/{v['n']} ({rate})")

        print("  matrice actuel -> futur (lignes=actuel, colonnes="
              "futur ; LEFT, STRAIGHT, RIGHT) :")
        for c, row in zip(CLASSES, s["transition_matrix_current_to_future"]):
            print(f"    {c:<9}{row}")


def main(args):
    """Génère le CSV anticipatif, le vérifie, écrit CSV + statistiques."""
    check_splits(args.splits)

    source = Path(args.csv)
    out = Path(
        args.out or f"data/subsets/full_v1_future_h{args.horizon_frames}.csv"
    )

    if out.resolve() == source.resolve():
        raise ValueError("La sortie ne peut pas être le CSV source.")

    if out.exists() and not args.overwrite:
        raise FileExistsError(
            f"{out} existe déjà (utiliser --overwrite pour le régénérer)."
        )

    rows, fieldnames = read_source(source, set(args.splits))

    if "piste" not in fieldnames:
        raise ValueError("Le CSV source doit contenir la colonne piste.")

    # Génération puis re-vérification indépendante avant toute écriture
    out_rows, dropped = generate_future_rows(rows, args.horizon_frames)
    verify_future_rows(out_rows, rows, args.horizon_frames)

    columns = ["image_path", "label", "split", "video_id", "piste"]
    columns += EXTRA_COLUMNS

    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(out_rows)

    stats = compute_stats(rows, out_rows, dropped, args.horizon_frames)
    stats["source_csv"] = str(source)
    stats["output_csv"] = str(out)
    stats["splits_processed"] = list(args.splits)

    stats_path = out.with_suffix(".stats.json")

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print_stats(stats)
    print(f"\nVérification interne : {len(out_rows)} lignes OK")
    print("CSV      :", out)
    print("Stats    :", stats_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument("--csv", default=DEFAULT_SOURCE)
    parser.add_argument("--horizon-frames", type=int, required=True)
    parser.add_argument("--out")
    parser.add_argument(
        "--splits", nargs="+", default=list(ALLOWED_SPLITS),
        choices=ALLOWED_SPLITS,
    )
    parser.add_argument("--overwrite", action="store_true")

    main(parser.parse_args())
