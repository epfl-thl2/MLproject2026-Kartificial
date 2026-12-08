"""Comparaison appariée E0 (statique) / modèles temporels sur les MÊMES cibles.

Les cibles sont identifiées par (video_id, piste, image_path) ; on prend
l'intersection des cibles valides de tous les modèles temporels (stride 2
exige plus de contexte que stride 1, donc ses cibles sont un sous-ensemble).

Seul le split de validation est autorisé : le split test ne doit pas
servir à la sélection de modèles.

Exemple :
    python -m ml.compare_temporal --csv data/subsets/full_v1_temporal.csv \
      --root "$root" --baseline runs/full_v1_baseline/best_model.pt \
      --temporal E6=runs/full_v1_temporal/best_model.pt \
      --temporal E7=runs/full_v1_temporal_stride2/best_model.pt \
      --out-csv runs/compare_E0_E6_E7_val.csv
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from ml.evaluate_temporal import CLASSES, get_frame_stride, report
from ml.sequence_dataset import MarioKartSequenceDataset
from ml.temporal_model import TemporalResNet18
from ml.train import create_model_from_checkpoint

CHECK_KEYS = ["input_size", "mean", "std", "label_to_id"]


def target_id(row):
    """Identifiant stable d'une cible : (vidéo, piste, chemin de l'image)."""
    return (row["video_id"], row["piste"], row["image_path"])


def parse_named_checkpoint(text):
    """Analyse un argument `NOM=chemin` (type argparse de --temporal/--model)."""
    name, sep, path = text.partition("=")

    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(
            "Format attendu : NOM=chemin/vers/best_model.pt"
        )

    return name, path


def load_temporal(path, device):
    """Charge un checkpoint temporel et reconstruit le modèle (mode eval)."""
    checkpoint = torch.load(
        path, map_location=device, weights_only=True
    )

    model = TemporalResNet18(
        sequence_length=checkpoint["sequence_length"],
        pretrained=False,
        hidden_dim=checkpoint["hidden_dim"],
        dropout=checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    return checkpoint, model


def count_parameters(model):
    """Nombre total de paramètres du modèle."""
    return sum(p.numel() for p in model.parameters())


def split_frame_ids(csv_path, split):
    """Toutes les frames (video, piste, indice) d'un split du CSV."""
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        return {
            (
                r["video_id"],
                r["piste"],
                MarioKartSequenceDataset.frame_index(r["image_path"]),
            )
            for r in csv.DictReader(f)
            if r["split"] == split
        }


def verify_windows(dataset, stride, existing_frames):
    """Vérifie que les fenêtres respectent bien le stride annoncé.

    Contrôle : écart exact `stride` entre frames consécutives, une seule
    (vidéo, piste) par fenêtre, aucune frame intermédiaire manquante.
    Lève une erreur au moindre écart ; renvoie un résumé sinon.
    """
    index_of = MarioKartSequenceDataset.frame_index
    steps = set()

    for sequence in dataset.samples:
        indices = [index_of(r["image_path"]) for r in sequence]
        steps.update(b - a for a, b in zip(indices, indices[1:]))

        groups = {(r["video_id"], r["piste"]) for r in sequence}
        if len(groups) != 1:
            raise RuntimeError(f"Fenêtre multi-piste : {groups}")

        video, piste = next(iter(groups))
        missing = [
            i for i in range(indices[0], indices[-1] + 1)
            if (video, piste, i) not in existing_frames
        ]
        if missing:
            raise RuntimeError(
                f"Frames manquantes {missing} dans {sequence[-1]['image_path']}"
            )

    if steps != {stride}:
        raise RuntimeError(
            f"Écarts entre frames {sorted(steps)} != stride {stride}"
        )

    return f"{len(dataset)} fenêtres, écart constant = {stride}"


def class_recalls(targets, predictions):
    """Rappel de chacune des 3 classes (NaN si la classe n'a aucun exemple)."""
    recalls = []

    for c in range(3):
        mask = targets == c
        recalls.append(
            float((predictions[mask] == c).mean()) if mask.any()
            else float("nan")
        )

    return recalls


def macro_f1_present(targets, predictions):
    """Macro-F1 sur les classes présentes (utile pour un petit groupe)."""
    labels = sorted(set(targets.tolist()) | set(predictions.tolist()))

    return f1_score(
        targets, predictions, labels=labels,
        average="macro", zero_division=0,
    )


def main(args):
    """Évalue E0 et les modèles temporels sur les mêmes cibles de validation."""

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device :", device)

    baseline_checkpoint = torch.load(
        args.baseline, map_location=device, weights_only=True
    )

    baseline_model = create_model_from_checkpoint(baseline_checkpoint)
    baseline_model.to(device).eval()

    info = {
        "E0": {
            "epoch": baseline_checkpoint["epoch"],
            "params": count_parameters(baseline_model),
            "logged_f1": baseline_checkpoint["val_macro_f1"],
        }
    }

    # 1. Charger les modèles temporels et vérifier la compatibilité
    temporal = {}

    for name, path in args.temporal:
        checkpoint, model = load_temporal(path, device)

        for key in CHECK_KEYS:
            if checkpoint[key] != baseline_checkpoint[key]:
                raise ValueError(
                    f"{name} : configuration incompatible ({key})"
                )

        stride = get_frame_stride(checkpoint, path)
        temporal[name] = {
            "checkpoint": checkpoint,
            "model": model,
            "stride": stride,
        }
        info[name] = {
            "epoch": checkpoint["epoch"],
            "params": count_parameters(model),
            "logged_f1": checkpoint["val_macro_f1"],
        }

    transform = transforms.Compose([
        transforms.Resize(tuple(baseline_checkpoint["input_size"])),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=baseline_checkpoint["mean"],
            std=baseline_checkpoint["std"],
        ),
    ])

    # 2. Un dataset par modèle ; cibles communes = intersection
    for name, entry in temporal.items():
        print(f"\n--- {name} (stride {entry['stride']}) ---")
        entry["dataset"] = MarioKartSequenceDataset(
            csv_path=args.csv,
            root_dir=args.root,
            split="val",
            sequence_length=entry["checkpoint"]["sequence_length"],
            transform=transform,
            frame_stride=entry["stride"],
        )
        entry["index"] = {
            target_id(row): i
            for i, row in enumerate(entry["dataset"].rows)
        }

    # Vérifier que chaque dataset respecte réellement son stride
    existing = split_frame_ids(args.csv, "val")

    print("\n=== Vérification des fenêtres ===")
    for name, entry in temporal.items():
        summary = verify_windows(
            entry["dataset"], entry["stride"], existing
        )
        print(f"{name} (stride {entry['stride']}) : {summary} -> OK")

    # Cibles communes = intersection des cibles de tous les modèles
    # (stride 2 exige plus de contexte : ses cibles sont un sous-ensemble).
    # L'ordre trié garantit le même ordre pour tous les prédicteurs.
    common = set.intersection(
        *(set(e["index"]) for e in temporal.values())
    )
    ordered_ids = sorted(common)

    print(f"\nCibles communes : {len(ordered_ids)}")
    for name, entry in temporal.items():
        print(f"  {name} : {len(entry['index'])} cibles propres")

    # 3. Inférence appariée
    names = ["E0"] + list(temporal)
    predictions = {n: [] for n in names}
    scores = {n: [] for n in names}
    labels_seen = {}
    first = True

    with torch.inference_mode():
        for name, entry in temporal.items():
            subset = Subset(
                entry["dataset"],
                [entry["index"][i] for i in ordered_ids],
            )
            loader = DataLoader(
                subset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
            )

            labels_all = []

            for images, labels in loader:
                images = images.to(device)

                logits = entry["model"](images)
                probs = torch.softmax(logits, dim=1).cpu()
                predictions[name].extend(probs.argmax(dim=1).tolist())
                scores[name].extend(probs.tolist())
                labels_all.extend(labels.tolist())

                if first:
                    # E0 ne voit que la dernière frame (identique quel
                    # que soit le stride, puisque c'est la cible).
                    base_logits = baseline_model(images[:, -1])
                    base_probs = torch.softmax(base_logits, dim=1).cpu()
                    predictions["E0"].extend(
                        base_probs.argmax(dim=1).tolist()
                    )
                    scores["E0"].extend(base_probs.tolist())

            first = False
            labels_seen[name] = labels_all

    # 4. Les labels doivent être identiques pour tous les modèles
    # (sinon l'appariement est invalide : on arrête plutôt que comparer)
    reference = next(iter(labels_seen.values()))

    for name, labels_all in labels_seen.items():
        if labels_all != reference:
            raise RuntimeError(
                f"{name} : labels différents -> appariement invalide"
            )

    targets = np.array(reference)
    preds = {n: np.array(p) for n, p in predictions.items()}

    # 5. Rapports
    print("\nNombre de cibles appariées :", len(targets))

    for n in names:
        report(n, targets, preds[n])

    print("\n=== Résumé ===")
    print(f"{'Modèle':<8}{'Acc':>8}{'MacroF1':>9}"
          f"{'RecL':>8}{'RecS':>8}{'RecR':>8}"
          f"{'Epoque':>8}{'Params':>13}")

    for n in names:
        rec = class_recalls(targets, preds[n])
        print(
            f"{n:<8}{accuracy_score(targets, preds[n]):>8.4f}"
            f"{macro_f1_present(targets, preds[n]):>9.4f}"
            f"{rec[0]:>8.3f}{rec[1]:>8.3f}{rec[2]:>8.3f}"
            f"{info[n]['epoch']:>8}{info[n]['params']:>13,}"
        )

    support = [int((targets == c).sum()) for c in range(3)]
    print("\nSupport réel        : "
          + ", ".join(f"{c}={s}" for c, s in zip(CLASSES, support)))

    for n in names:
        counts = [int((preds[n] == c).sum()) for c in range(3)]
        print(f"Prédictions {n:<7}: "
              + ", ".join(f"{c}={k}" for c, k in zip(CLASSES, counts)))

    print("\nMacro-F1 enregistré à l'entraînement (cibles propres du "
          "modèle, donc comparable seulement si les cibles coïncident) :")
    for n in names:
        print(f"  {n} : {info[n]['logged_f1']:.6f}")

    # 6. Rapport par piste
    groups = defaultdict(list)

    for i, (video, piste, _) in enumerate(ordered_ids):
        groups[(video, piste)].append(i)

    print("\n=== Par piste (accuracy / macro-F1 des classes présentes) ===")
    print(f"{'video/piste':<34}{'n':>6}" + "".join(f"{n:>16}" for n in names))

    for key, idx in sorted(groups.items()):
        idx = np.array(idx)
        cells = []

        for n in names:
            acc = accuracy_score(targets[idx], preds[n][idx])
            f1 = macro_f1_present(targets[idx], preds[n][idx])
            cells.append(f"{acc:.3f}/{f1:.3f}")

        print(
            f"{'/'.join(key):<34}{len(idx):>6}"
            + "".join(f"{c:>16}" for c in cells)
        )

    # 7. Export par cible
    if args.out_csv:
        out = Path(args.out_csv)
        out.parent.mkdir(parents=True, exist_ok=True)

        header = ["video_id", "piste", "image_path", "label"]
        for n in names:
            header += [f"{n}_pred"] + [
                f"{n}_p_{c.lower()}" for c in CLASSES
            ]

        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)

            for i, (video, piste, path) in enumerate(ordered_ids):
                row = [video, piste, path, CLASSES[targets[i]]]
                for n in names:
                    row.append(CLASSES[preds[n][i]])
                    row += [f"{p:.6f}" for p in scores[n][i]]
                writer.writerow(row)

        print("\nPrédictions par cible :", out)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--csv", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument(
        "--temporal",
        action="append",
        required=True,
        type=parse_named_checkpoint,
        help="NOM=chemin ; répéter pour chaque modèle temporel",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-csv")

    main(parser.parse_args())
