"""Train a fresh FT3 member or fine-tune an editable released member."""

import argparse
import csv
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .evaluate import metrics
from .model import CLASSES, FT3, SEEDS, backbone, head, load_individual
from .preprocess import preprocess_crop


def soft3(labels, angles):
    """Historical P1 targets with linear softening from 12° to 18°."""
    left = ((-angles-12)/6).clamp(0, 1)
    right = ((angles-12)/6).clamp(0, 1)
    soft = torch.stack((left, 1-left-right, right), dim=1)
    hard = F.one_hot(labels, num_classes=3).to(angles.dtype)
    return torch.where(((angles.abs()-15).abs() < 3)[:, None], soft, hard)


class Crops(Dataset):
    def __init__(self, path, root, split):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            self.rows = list(csv.DictReader(stream))
        if not self.rows or any(row["split"] != split for row in self.rows):
            raise ValueError(f"{path} must contain only {split} rows")
        self.root = root

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["image_path"]) as image:
            pixels = preprocess_crop(image, source=row["source"].casefold())
        return pixels, CLASSES.index(row["label"]), float(row["angle"])


def epoch(model, loader, device, optimizer=None, use_soft=True):
    training = optimizer is not None
    model.eval()
    model.head.train(training)
    truth, predicted = [], []
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    tune_backbone = any(p.requires_grad for p in model.backbone.parameters())
    with torch.set_grad_enabled(training):
        for crops, labels, angles in loader:
            crops, labels = crops.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            if tune_backbone:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    logits = model(crops)
            else:
                with torch.no_grad():
                    features = torch.cat([model.encode(chunk) for chunk in crops.split(16)])
                logits = model.head(features)
            if training:
                targets = soft3(labels, angles.to(device, dtype=torch.float32)) if use_soft else labels
                F.cross_entropy(logits.float(), targets).backward()
                if tune_backbone:
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
                optimizer.step()
            truth.extend(CLASSES[i] for i in labels.tolist())
            predicted.extend(CLASSES[i] for i in logits.argmax(-1).tolist())
    return metrics(truth, predicted)


def fit(model, train_data, val_data, *, device, blocks, seed, epochs, patience, soft_targets, embeddings=False, norm=False):
    model.set_trainable(blocks, embeddings=embeddings, norm=norm)
    parameters = [{"params": model.head.parameters(), "lr": 1e-4 if blocks or embeddings or norm else 1e-3}]
    trainable = [parameter for parameter in model.backbone.parameters() if parameter.requires_grad]
    if trainable:
        parameters.append({"params": trainable, "lr": 1e-5})
    opt = torch.optim.AdamW(parameters, weight_decay=1e-4)
    batch_size = 32 if trainable else 256
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_data, batch_size=batch_size)
    best, best_epoch, state = -1., 0, None
    for step in range(1, epochs+1):
        tr = epoch(model, train_loader, device, opt, use_soft=soft_targets)
        score = epoch(model, val_loader, device)
        print(f"Epoch {step}: train F1 {tr['macro_f1']:.4f}, validation F1 {score['macro_f1']:.4f}", flush=True)
        if score["macro_f1"] > best + .001:
            best, best_epoch = score["macro_f1"], step
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if step-best_epoch >= patience:
            break
    model.load_state_dict(state, strict=True)
    return {"validation_macro_f1": best, "epoch": best_epoch}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--val", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--from-release", action="store_true")
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--blocks", type=int, choices=range(13), default=4)
    parser.add_argument("--unfreeze-embeddings", action="store_true")
    parser.add_argument("--unfreeze-norm", action="store_true")
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=12)
    args = parser.parse_args()
    if args.out.exists() or args.max_epochs < 1:
        parser.error("--out must be a new file and --max-epochs must be positive")
    train_data = Crops(args.train, args.dataset_root, "train")
    val_data = Crops(args.val, args.dataset_root, "val")
    if {row["track"] for row in train_data.rows} & {row["track"] for row in val_data.rows}:
        parser.error("Training and validation must be disjoint by circuit")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if args.from_release:
        model = load_individual(args.seed, assets_dir=args.assets_dir, device=device)
    else:
        model = FT3(backbone(args.assets_dir), head()).to(device)
        fit(model, train_data, val_data, device=device, blocks=0, seed=args.seed, epochs=30,
            patience=5, soft_targets=not args.hard)
    result = fit(model, train_data, val_data, device=device, blocks=args.blocks, seed=args.seed,
                 epochs=args.max_epochs, patience=3, soft_targets=not args.hard,
                 embeddings=args.unfreeze_embeddings, norm=args.unfreeze_norm)
    with args.out.open("xb") as stream:
        torch.save({"state_dict": model.state_dict(), "seed": args.seed, **result}, stream)


if __name__ == "__main__":
    main()
