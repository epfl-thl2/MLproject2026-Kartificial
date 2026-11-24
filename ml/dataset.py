
import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


LABEL_TO_ID = {
    "LEFT": 0,
    "STRAIGHT": 1,
    "RIGHT": 2,
}


class MarioKartDataset(Dataset):
    def __init__(self, csv_path, root_dir, split=None, transform=None):
        self.root_dir = Path(root_dir)

        with open(csv_path, newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))

        # Sélectionner le split demandé
        if split is not None:
            self.rows = [
                row for row in self.rows
                if row["split"] == split
            ]

        # Exclure les images de fin de course
        self.rows = [
            row for row in self.rows
            if row["label"].strip().upper() != "NA"
        ]

        if not self.rows:
            raise ValueError("Dataset vide après filtrage.")

        # Normaliser et vérifier les labels
        for row in self.rows:
            row["label"] = row["label"].strip().upper()

            if row["label"] not in LABEL_TO_ID:
                raise ValueError(f"Label inconnu: {row['label']}")

        # Prétraitement des images
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
    
    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        image_path = self.root_dir / row["image_path"]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        image = self.transform(image)

        label = LABEL_TO_ID[row["label"]]
        label = torch.tensor(label, dtype=torch.long)

        return image, label
