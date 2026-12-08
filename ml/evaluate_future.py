"""Évaluation anticipative de modèles statiques sur un CSV d'horizon h.

Chaque modèle ne reçoit QUE l'image actuelle (frame i) ; sa prédiction est
comparée au label futur (frame i+h, colonne `label` du CSV). Tous les
prédicteurs sont évalués sur exactement les mêmes cibles :

  * les modèles donnés par --model (ex. E0, entraîné sur la direction
    immédiate, utilisé ici comme baseline de persistance réaliste) ;
  * persistence_oracle : prédit le label futur par le VRAI label actuel
    (référence hors de portée d'un modèle) ;
  * B0_majority : classe majoritaire du train (label futur).

Catégories : exemples « stables » (current_label == label) et
« transitions » (current_label != label).

Seuls train et val sont autorisés (jamais le test).

Exemple :
    python -m ml.evaluate_future --csv data/subsets/full_v1_future_h5.csv \
      --root "$root" --model E0=runs/full_v1_baseline/best_model.pt
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from ml.baseline_persistence import scores
from ml.compare_temporal import macro_f1_present, parse_named_checkpoint
from ml.dataset import LABEL_TO_ID, MarioKartDataset
from ml.train import (
    FRAME_RATE_FPS,
    create_model_from_checkpoint,
    detect_horizon,
)

CLASSES = ["LEFT", "STRAIGHT", "RIGHT"]
CHECK_KEYS = ["input_size", "mean", "std", "label_to_id"]
ORACLE = "persistence_oracle"
MAJORITY = "B0_majority"


def subset_accuracy(y_true, y_pred, mask):
    """Effectif et accuracy sur le sous-ensemble `mask` (None si vide)."""
    n = int(mask.sum())

    return {
        "n": n,
        "accuracy": float((y_true[mask] == y_pred[mask]).mean())
        if n else None,
    }


def transition_metrics(y_true, y_pred, y_current):
    """Résultats par type de transition (label actuel -> label futur).

    Pour chaque paire a -> b (a != b) : nombre d'exemples, accuracy
    (prédiction == b), répartition des prédictions et part des
    prédictions restées sur le label actuel a (anticipation manquée).
    """
    result = {}

    for a, current in enumerate(CLASSES):
        for b, future in enumerate(CLASSES):
            if a == b:
                continue

            mask = (y_current == a) & (y_true == b)
            n = int(mask.sum())
            predicted = [int((y_pred[mask] == c).sum()) for c in range(3)]

            result[f"{current}->{future}"] = {
                "n": n,
                "accuracy": predicted[b] / n if n else None,
                "predicted_as": dict(zip(CLASSES, predicted)),
                "kept_current_label": predicted[a] / n if n else None,
            }

    return result


def anticipation_metrics(y_true, y_pred, y_current, pistes):
    """Métriques globales, stables/transitions et par piste."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    y_current, pistes = np.asarray(y_current), np.asarray(pistes)

    stable = y_current == y_true

    result = scores(y_true, y_pred)
    result["stable"] = subset_accuracy(y_true, y_pred, stable)
    result["transition"] = subset_accuracy(y_true, y_pred, ~stable)
    result["accuracy_vs_current_label"] = float(
        (y_current == y_pred).mean()
    )
    result["transitions"] = transition_metrics(y_true, y_pred, y_current)

    result["per_piste"] = {}

    for piste in sorted(set(pistes.tolist())):
        m = pistes == piste
        result["per_piste"][piste] = {
            "n": int(m.sum()),
            "accuracy": float((y_true[m] == y_pred[m]).mean()),
            "macro_f1_present_classes": float(
                macro_f1_present(y_true[m], y_pred[m])
            ),
            "stable": subset_accuracy(y_true[m], y_pred[m], stable[m]),
            "transition": subset_accuracy(
                y_true[m], y_pred[m], ~stable[m]
            ),
        }

    return result


def load_static_model(path, device):
    """Charge un checkpoint statique ; renvoie (checkpoint, modèle en eval)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    # Lève une erreur pour un modèle temporel (non supporté ici)
    model = create_model_from_checkpoint(checkpoint)

    return checkpoint, model.to(device).eval()


def majority_class(csv_path):
    """Classe majoritaire du label futur sur le split train."""
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        counts = Counter(
            r["label"] for r in csv.DictReader(f) if r["split"] == "train"
        )

    return counts.most_common(1)[0][0]


def write_csv(path, header, rows):
    """Écrit un CSV (en-tête + lignes) en UTF-8."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def print_summary(results, horizon):
    """Tableau récapitulatif : un prédicteur par ligne."""
    print(f"\n=== Résumé (horizon {horizon} frames = "
          f"{horizon / FRAME_RATE_FPS:.1f} s) ===")
    print(f"{'Prédicteur':<20}{'Acc':>8}{'MacroF1':>9}"
          f"{'Stables':>10}{'Transit.':>10}{'Acc/actuel':>12}")

    for name, r in results.items():
        st, tr = r["stable"]["accuracy"], r["transition"]["accuracy"]
        print(
            f"{name:<20}{r['accuracy']:>8.4f}{r['macro_f1']:>9.4f}"
            f"{st:>10.4f}{tr:>10.4f}{r['accuracy_vs_current_label']:>12.4f}"
        )

    first = next(iter(results.values()))
    print(f"\nExemples : {first['n']} (stables={first['stable']['n']}, "
          f"transitions={first['transition']['n']})")


def main(args):
    """Évalue les modèles et les baselines sur les mêmes cibles anticipatives."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device :", device)

    # 1. Charger les modèles et vérifier qu'ils partagent le même
    # prétraitement (une seule transformation sert pour tous).
    models = {}
    reference = None

    for name, path in args.model:
        checkpoint, model = load_static_model(path, device)

        if reference is None:
            reference = checkpoint
        else:
            for key in CHECK_KEYS:
                if checkpoint[key] != reference[key]:
                    raise ValueError(f"{name} : {key} incompatible")

        models[name] = (path, checkpoint, model)

    transform = transforms.Compose([
        transforms.Resize(tuple(reference["input_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=reference["mean"], std=reference["std"]),
    ])

    dataset = MarioKartDataset(
        csv_path=args.csv, root_dir=args.root,
        split=args.split, transform=transform,
    )

    for column in ("current_label", "horizon_frames", "piste"):
        if column not in dataset.rows[0]:
            raise ValueError(
                f"Colonne {column} absente : utiliser un CSV produit "
                "par ml.prepare_future."
            )

    horizon = detect_horizon(dataset.rows)
    rows = dataset.rows

    print(f"CSV : {args.csv} | split : {args.split} | "
          f"horizon : {horizon} frames | cibles : {len(rows)}")

    for name, (_, checkpoint, _) in models.items():
        trained = checkpoint.get("horizon_frames", 0)
        kind = "immédiat" if trained == 0 else f"anticipatif h={trained}"
        note = "" if trained == horizon else (
            "  (≠ horizon du CSV : baseline de persistance réaliste)"
            if trained == 0 else "  (ATTENTION : horizon différent)"
        )
        print(f"  {name} : modèle {kind}, époque {checkpoint['epoch']}{note}")

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )

    # 2. Inférence : chaque modèle ne reçoit QUE l'image actuelle (frame i)
    predictions = {name: [] for name in models}
    probabilities = {name: [] for name in models}
    targets = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)

            for name, (_, _, model) in models.items():
                probs = torch.softmax(model(images), dim=1).cpu()
                predictions[name].extend(probs.argmax(dim=1).tolist())
                probabilities[name].extend(probs.tolist())

            targets.extend(labels.tolist())

    y_true = np.array(targets)
    y_current = np.array([LABEL_TO_ID[r["current_label"]] for r in rows])
    pistes = [r["piste"] for r in rows]

    if not np.array_equal(
        y_true, np.array([LABEL_TO_ID[r["label"]] for r in rows])
    ):
        raise RuntimeError("Ordre des cibles incohérent")

    # 3. Baselines de référence évaluées sur les MÊMES cibles :
    # B0 = classe majoritaire du train ; oracle = vrai label actuel
    majority = majority_class(args.csv)
    preds = {n: np.array(p) for n, p in predictions.items()}
    preds[ORACLE] = y_current.copy()
    preds[MAJORITY] = np.full_like(y_true, LABEL_TO_ID[majority])

    results = {
        name: anticipation_metrics(y_true, p, y_current, pistes)
        for name, p in preds.items()
    }

    # ---- Affichage ----
    print_summary(results, horizon)

    for name, r in results.items():
        print(f"\n--- {name} ---")
        print(f"{'classe':<10}{'precision':>10}{'recall':>9}{'f1':>9}"
              f"{'support':>9}{'n_préd':>8}")
        for c, v in r["per_class"].items():
            print(f"{c:<10}{v['precision']:>10.4f}{v['recall']:>9.4f}"
                  f"{v['f1']:>9.4f}{v['support']:>9}{v['predicted']:>8}")
        print("Matrice de confusion (lignes=label futur, colonnes=prédit) :")
        for c, row in zip(CLASSES, r["confusion_matrix"]):
            print(f"  {c:<9}{row}")

    print("\n=== Transitions (label actuel -> label futur) ===")
    names = list(results)
    print(f"{'transition':<20}{'n':>6}  " + "".join(
        f"{n[:18]:>26}" for n in names))
    print(f"{'':<26}  " + "".join(
        f"{'acc  | gardé actuel':>26}" for _ in names))

    for pair, t in results[names[0]]["transitions"].items():
        cells = []
        for n in names:
            v = results[n]["transitions"][pair]
            acc = "n/a" if v["accuracy"] is None else f"{v['accuracy']:.3f}"
            kept = ("n/a" if v["kept_current_label"] is None
                    else f"{v['kept_current_label']:.3f}")
            cells.append(f"{acc} | {kept}")
        print(f"{pair:<20}{t['n']:>6}  " + "".join(f"{c:>26}" for c in cells))

    print("\n=== Par piste (accuracy / macro-F1 classes présentes) ===")
    names = list(results)
    print(f"{'piste':<30}{'n':>6}" + "".join(f"{n[:14]:>16}" for n in names))
    for piste in results[names[0]]["per_piste"]:
        cells = []
        for n in names:
            p = results[n]["per_piste"][piste]
            cells.append(f"{p['accuracy']:.3f}/{p['macro_f1_present_classes']:.3f}")
        print(f"{piste:<30}{results[names[0]]['per_piste'][piste]['n']:>6}"
              + "".join(f"{c:>16}" for c in cells))

    # ---- Fichiers exploitables pour le rapport ----
    # (metrics.json complet + un CSV par type de tableau + les prédictions)
    out_dir = Path(
        args.out_dir or f"runs/future_eval_h{horizon}_{args.split}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "csv": args.csv,
        "split": args.split,
        "horizon_frames": horizon,
        "horizon_seconds": horizon / FRAME_RATE_FPS,
        "fps": FRAME_RATE_FPS,
        "n_targets": len(rows),
        "majority_class_train": majority,
        "models": {
            name: {
                "checkpoint": str(path),
                "epoch": ckpt["epoch"],
                "trained_horizon_frames": ckpt.get("horizon_frames", 0),
            }
            for name, (path, ckpt, _) in models.items()
        },
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": results}, f,
                  indent=2, ensure_ascii=False)

    write_csv(
        out_dir / "summary.csv",
        ["predictor", "n", "accuracy", "macro_f1", "stable_n",
         "stable_accuracy", "transition_n", "transition_accuracy",
         "accuracy_vs_current_label"],
        [[n, r["n"], r["accuracy"], r["macro_f1"],
          r["stable"]["n"], r["stable"]["accuracy"],
          r["transition"]["n"], r["transition"]["accuracy"],
          r["accuracy_vs_current_label"]] for n, r in results.items()],
    )

    write_csv(
        out_dir / "per_class.csv",
        ["predictor", "class", "precision", "recall", "f1",
         "support", "predicted"],
        [[n, c, v["precision"], v["recall"], v["f1"], v["support"],
          v["predicted"]]
         for n, r in results.items() for c, v in r["per_class"].items()],
    )

    write_csv(
        out_dir / "confusion_matrices.csv",
        ["predictor", "true_class", "pred_LEFT", "pred_STRAIGHT",
         "pred_RIGHT"],
        [[n, c] + row for n, r in results.items()
         for c, row in zip(CLASSES, r["confusion_matrix"])],
    )

    write_csv(
        out_dir / "transitions.csv",
        ["predictor", "current_label", "future_label", "n", "accuracy",
         "pred_LEFT", "pred_STRAIGHT", "pred_RIGHT", "kept_current_label"],
        [[n, pair.split("->")[0], pair.split("->")[1], t["n"],
          t["accuracy"], t["predicted_as"]["LEFT"],
          t["predicted_as"]["STRAIGHT"], t["predicted_as"]["RIGHT"],
          t["kept_current_label"]]
         for n, r in results.items() for pair, t in r["transitions"].items()],
    )

    write_csv(
        out_dir / "per_piste.csv",
        ["predictor", "piste", "n", "accuracy", "macro_f1_present_classes",
         "stable_n", "stable_accuracy", "transition_n",
         "transition_accuracy"],
        [[n, piste, p["n"], p["accuracy"], p["macro_f1_present_classes"],
          p["stable"]["n"], p["stable"]["accuracy"], p["transition"]["n"],
          p["transition"]["accuracy"]]
         for n, r in results.items() for piste, p in r["per_piste"].items()],
    )

    header = ["image_path", "piste", "current_label", "future_label"]
    for n in preds:
        header.append(f"{n}_pred")
        if n in probabilities:
            header += [f"{n}_p_{c.lower()}" for c in CLASSES]

    pred_rows = []
    for i, r in enumerate(rows):
        row = [r["image_path"], r["piste"], r["current_label"], r["label"]]
        for n in preds:
            row.append(CLASSES[preds[n][i]])
            if n in probabilities:
                row += [f"{p:.6f}" for p in probabilities[n][i]]
        pred_rows.append(row)

    write_csv(out_dir / "predictions.csv", header, pred_rows)

    print("\nRésultats sauvegardés dans :", out_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--csv", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument(
        "--model", action="append", required=True,
        type=parse_named_checkpoint,
        help="NOM=chemin ; répéter pour comparer plusieurs modèles",
    )
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-dir")

    main(parser.parse_args())
