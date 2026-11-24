"""Audit visuel des labels (hors ligne, pour annotateur humain).

Génère une planche PNG par cas : la frame auditée au centre (encadrée)
et ses voisines (±context) du MÊME circuit, chacune avec son label.
Les frames voisines servent uniquement à juger l'annotation ; elles ne
sont jamais une entrée de modèle. Un manifeste CSV (colonnes `verdict`,
`corrected_label`, `notes` vides) est produit pour consigner l'audit.

Rappel de la définition des labels : direction que le joueur doit prendre
à l'instant de l'image (pas une seconde plus tard).

Modes :
  random : échantillon stratifié par classe, réparti entre les circuits ;
  errors : erreurs de haute confiance d'un modèle statique (--checkpoint),
           les plus suspectes pour du bruit d'annotation ;
  range  : suite explicite de frames (--range VIDEO DEBUT FIN).

Seuls train et val sont autorisés (jamais le test).

Exemples :
    python -m ml.audit_labels --root "$root" --mode random --per-class 20
    python -m ml.audit_labels --root "$root" --mode errors --per-class 20 \
      --checkpoint runs/full_v1_baseline/best_model.pt
    python -m ml.audit_labels --root "$root" --mode range \
      --range ghosts_special_cup 375 380
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ml.dataset import LABEL_TO_ID
from ml.sequence_dataset import MarioKartSequenceDataset

DEFAULT_CSV = "data/subsets/full_v1_temporal.csv"
ALLOWED_SPLITS = ("train", "val")
CLASSES = ["LEFT", "STRAIGHT", "RIGHT"]
COLORS = {
    "LEFT": (40, 110, 220),
    "STRAIGHT": (60, 60, 60),
    "RIGHT": (225, 120, 20),
}
MAX_RANGE_FRAMES = 15


def check_split(split):
    """Refuse tout split autre que train/val (le test ne s'audite pas)."""
    if split not in ALLOWED_SPLITS:
        raise ValueError(
            f"Split '{split}' interdit : seuls {ALLOWED_SPLITS} sont "
            "autorisés pour l'audit."
        )


def frame_index(row):
    """Indice de frame (suffixe numérique du nom de fichier) d'une ligne CSV."""
    return MarioKartSequenceDataset.frame_index(row["image_path"])


def load_groups(csv_path, split):
    """{(video_id, piste): {indice: ligne}} pour un split."""
    check_split(split)
    groups = defaultdict(dict)

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            if row["label"] not in LABEL_TO_ID:
                raise ValueError(f"Label inconnu : {row['label']}")

            idx = frame_index(row)
            key = (row["video_id"], row["piste"])

            if idx in groups[key]:
                raise ValueError(f"Frame dupliquée : {key}, {idx}")

            groups[key][idx] = row

    if not groups:
        raise ValueError(f"Aucune ligne pour le split {split}")

    return groups


def select_random(groups, per_class, seed=42):
    """Échantillon stratifié par classe, réparti entre les circuits."""
    rng = random.Random(seed)
    cases = []

    for label in CLASSES:
        pools = {}

        for key in sorted(groups):
            pool = [i for i, r in groups[key].items() if r["label"] == label]
            rng.shuffle(pool)
            if pool:
                pools[key] = pool

        chosen = []
        keys = sorted(pools)

        # Tourniquet entre circuits pour équilibrer la couverture
        while len(chosen) < per_class and any(pools[k] for k in keys):
            for key in keys:
                if pools[key] and len(chosen) < per_class:
                    chosen.append((key, pools[key].pop()))

        cases += [
            {"key": k, "index": i, "label": label} for k, i in chosen
        ]

    return cases


def select_errors(candidates, per_class):
    """Erreurs les plus confiantes, par classe réelle.

    candidates : dicts {key, index, label, pred, p_pred}.
    """
    cases = []

    for label in CLASSES:
        wrong = [
            c for c in candidates
            if c["label"] == label and c["pred"] != label
        ]
        wrong.sort(key=lambda c: -c["p_pred"])
        cases += wrong[:per_class]

    return cases


def select_range(groups, video, start, end):
    """Valide une plage de frames contiguës et renvoie la clé (vidéo, piste).

    Refuse une plage inversée, trop longue ou contenant des frames absentes.
    """
    if end < start:
        raise ValueError("FIN doit être >= DEBUT")
    if end - start + 1 > MAX_RANGE_FRAMES:
        raise ValueError(f"Plage limitée à {MAX_RANGE_FRAMES} frames")

    for key, frames in groups.items():
        if key[0] == video and start in frames:
            missing = [i for i in range(start, end + 1) if i not in frames]
            if missing:
                raise ValueError(f"Frames absentes de {key} : {missing}")
            return key

    raise ValueError(f"Frame {start} introuvable dans la vidéo {video}")


def context_cells(groups, key, first, last):
    """Cellules de first à last dans le MÊME circuit (None si absente)."""
    frames = groups[key]
    return [(i, frames.get(i)) for i in range(first, last + 1)]


def get_font(size):
    """Police par défaut de Pillow à la taille voulue (sans fichier externe)."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                      # anciennes versions de Pillow
        return ImageFont.load_default()


def render_sheet(path, title, cells, root, highlight=None, extras=None,
                 thumb_width=240):
    """Dessine une planche. cells : [(indice, ligne ou None)]."""
    extras = extras or {}
    font, small = get_font(14), get_font(12)
    margin, caption_h, title_h = 8, 40, 26
    thumbs = []

    for _, row in cells:
        thumb = None
        if row is not None:
            try:
                with Image.open(Path(root) / row["image_path"]) as img:
                    img = img.convert("RGB")
                    height = max(1, round(img.height * thumb_width / img.width))
                    thumb = img.resize((thumb_width, height))
            except OSError:
                thumb = None
        thumbs.append(thumb)

    thumb_height = max((t.height for t in thumbs if t), default=135)
    cell_h = thumb_height + caption_h
    width = len(cells) * (thumb_width + margin) + margin
    sheet = Image.new("RGB", (width, title_h + cell_h + 2 * margin), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 4), title, fill="black", font=font)

    for n, ((idx, row), thumb) in enumerate(zip(cells, thumbs)):
        x = margin + n * (thumb_width + margin)
        y = title_h + margin

        if thumb is None:
            draw.rectangle([x, y, x + thumb_width, y + thumb_height],
                           outline=(170, 170, 170))
            draw.text((x + 8, y + 8), "absente (hors circuit/trou)",
                      fill=(130, 130, 130), font=small)
        else:
            sheet.paste(thumb, (x, y))

        if idx == highlight:
            draw.rectangle([x - 3, y - 3, x + thumb_width + 3,
                            y + thumb_height + 3], outline="red", width=3)

        label = row["label"] if row else "-"
        draw.text((x, y + thumb_height + 3), f"#{idx}  {label}",
                  fill=COLORS.get(label, (120, 120, 120)), font=font)

        if idx in extras:
            draw.text((x, y + thumb_height + 21), extras[idx],
                      fill=(150, 0, 0), font=small)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def model_candidates(args, groups):
    """Prédictions d'un modèle statique sur tout le split (mode errors)."""
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms

    from ml.dataset import MarioKartDataset
    from ml.train import create_model_from_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device,
                      weights_only=True)

    transform = transforms.Compose([
        transforms.Resize(tuple(ckpt["input_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=ckpt["mean"], std=ckpt["std"]),
    ])
    dataset = MarioKartDataset(args.csv, args.root, args.split, transform)

    model = create_model_from_checkpoint(ckpt)
    model.to(device).eval()

    probs = []
    with torch.inference_mode():
        for images, _ in DataLoader(dataset, batch_size=32, shuffle=False,
                                    num_workers=4):
            probs += torch.softmax(model(images.to(device)), 1).cpu().tolist()

    candidates = []
    for row, p in zip(dataset.rows, probs):
        pred = max(range(3), key=lambda c: p[c])
        candidates.append({
            "key": (row["video_id"], row["piste"]),
            "index": frame_index(row),
            "label": row["label"],
            "pred": CLASSES[pred],
            "p_pred": p[pred],
        })

    return candidates


def main(args):
    """Sélectionne les cas selon le mode, dessine les planches, écrit le manifeste."""
    check_split(args.split)
    groups = load_groups(args.csv, args.split)
    out_dir = Path(args.out_dir or f"runs/audit_{args.split}_{args.mode}")
    manifest = []
    sheets = []

    # 1. Choix des cas à auditer selon le mode
    if args.mode == "random":
        cases = select_random(groups, args.per_class, args.seed)
    elif args.mode == "errors":
        if not args.checkpoint:
            raise ValueError("--checkpoint requis pour le mode errors")
        cases = select_errors(model_candidates(args, groups), args.per_class)
    else:
        if not args.range:
            raise ValueError("--range VIDEO DEBUT FIN requis")
        video, start, end = args.range[0], int(args.range[1]), int(args.range[2])
        key = select_range(groups, video, start, end)
        cases = [{"key": key, "index": start, "label": groups[key][start]["label"],
                  "range": (start, end)}]

    # 2. Une planche par cas : frame auditée + voisines du même circuit
    for n, case in enumerate(cases, 1):
        key, idx = case["key"], case["index"]
        start, end = case.get("range", (idx, idx))
        cells = context_cells(
            groups, key, start - args.context, end + args.context
        )
        extras = {}
        if "pred" in case:
            # ASCII : la police par défaut de Pillow n'affiche pas les accents
            extras[idx] = f"modele: {case['pred']} ({case['p_pred']:.2f})"

        name = f"case_{n:03d}_{case['label']}_{key[1]}_{idx}.png"
        title = (f"{key[0]} / {key[1]}  frame {idx}  "
                 f"label={case['label']}  [{args.split}]")
        render_sheet(out_dir / name, title, cells, args.root,
                     highlight=None if "range" in case else idx,
                     extras=extras)
        sheets.append(name)

        # Ligne du manifeste : verdict/corrected_label/notes à remplir à la main
        manifest.append({
            "case_id": n, "mode": args.mode, "split": args.split,
            "image_path": groups[key][idx]["image_path"],
            "video_id": key[0], "piste": key[1], "frame_index": idx,
            "label": case["label"],
            "model_pred": case.get("pred", ""),
            "model_confidence": f"{case['p_pred']:.4f}" if "pred" in case else "",
            "sheet": name, "verdict": "", "corrected_label": "", "notes": "",
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "audit_manifest.csv"

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)

    print(f"{len(sheets)} planches dans {out_dir}")
    print("Manifeste :", manifest_path)
    print("Remplir `verdict` (ok / faux / ambigu) et `corrected_label`.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--root", required=True)
    parser.add_argument("--split", choices=ALLOWED_SPLITS, default="val")
    parser.add_argument("--mode", choices=["random", "errors", "range"],
                        default="random")
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--context", type=int, default=3,
                        help="frames voisines de chaque côté")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", help="modèle statique (mode errors)")
    parser.add_argument("--range", nargs=3, metavar=("VIDEO", "DEBUT", "FIN"))
    parser.add_argument("--out-dir")

    main(parser.parse_args())
