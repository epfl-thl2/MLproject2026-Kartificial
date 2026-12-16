"""Dataset PyTorch statique : une image -> une classe de direction.

`MarioKartDataset` lit un CSV (colonnes image_path, label, split, ...), garde
le split demandé, convertit chaque image en RGB, applique la transformation
fournie et renvoie `(image [C,H,W], label entier)`.

Mapping figé des classes (ne jamais le changer sans recréer les checkpoints) :
    LEFT = 0, STRAIGHT = 1, RIGHT = 2

Ce module sert aussi pour les CSV anticipatifs de `ml.prepare_future` : la
colonne `label` y contient le label futur, donc le dataset n'a besoin
d'aucune modification pour entraîner un modèle anticipatif.
"""
import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from ml.kart_mask import mask_rgb_image


# Identifiants entiers des classes ; l'ordre sert aussi pour les matrices
# de confusion (lignes/colonnes LEFT, STRAIGHT, RIGHT) dans tout le projet.
LABEL_TO_ID = {
    "LEFT": 0,
    "STRAIGHT": 1,
    "RIGHT": 2,
}


class MarioKartDataset(Dataset):
    """Dataset d'images statiques filtré par split.

    Args:
        csv_path: CSV avec au moins image_path, label, split.
        root_dir: racine du dataset ; image_path est relatif à ce dossier.
        split: "train", "val" ou "test" ; None garde toutes les lignes.
        transform: transformation PIL -> tenseur (défaut : resize 224x224).
    """

    def __init__(self, csv_path, root_dir, split=None, transform=None, *,
                 mask_kart=False, include_angle=False):
        self.root_dir = Path(root_dir)
        self.mask_kart = mask_kart
        self.include_angle = include_angle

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
        """Nombre d'images du split."""
        return len(self.rows)

    def __getitem__(self, index):
        """Charge l'image `index` et renvoie (tenseur image, label long)."""
        row = self.rows[index]

        image_path = self.root_dir / row["image_path"]

        # convert("RGB") unifie les images en 3 canaux (PNG/JPEG variés)
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.mask_kart:
            image = mask_rgb_image(image, row["video_id"])
        image = self.transform(image)

        label = LABEL_TO_ID[row["label"]]
        label = torch.tensor(label, dtype=torch.long)

        if self.include_angle:
            return image, label, torch.tensor(float(row["angle"]), dtype=torch.float32)

        return image, label
