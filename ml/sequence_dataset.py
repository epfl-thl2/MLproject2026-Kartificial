"""Dataset temporel : fenêtres causales de frames consécutives.

`MarioKartSequenceDataset` construit, pour chaque frame cible d'indice t, la
fenêtre [t-(T-1)*s, ..., t-s, t] (T = `sequence_length`, s = `frame_stride`)
et renvoie `(tenseur [T,C,H,W], label de la frame t)`. Le modèle ne reçoit
JAMAIS une frame future : la dernière frame de la fenêtre est la frame cible.

Règles de construction :
  * les frames sont regroupées par (vidéo, piste) ; l'indice de frame est le
    suffixe numérique du nom de fichier (les images sont consécutives, 5 FPS) ;
  * une fenêtre n'est gardée que si TOUTES les frames de first_index à t
    existent (y compris les intermédiaires sautés par le stride) : aucune
    fenêtre ne traverse un trou, une piste ou une vidéo ;
  * `stride=1` donne E6 (T=3, 0,4 s de contexte), `stride=2` donne E7 (0,8 s).

`self.rows` contient la dernière ligne de chaque fenêtre (la cible) : utile
pour les distributions de classes et pour apparier les cibles entre modèles.
"""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from ml.dataset import LABEL_TO_ID


class MarioKartSequenceDataset(Dataset):
    """Fenêtres temporelles causales pour le modèle temporel.

    Args:
        csv_path: CSV avec image_path, label, split, video_id, piste.
        root_dir: racine du dataset.
        split: "train", "val" ou "test".
        sequence_length: nombre de frames T par fenêtre.
        transform: transformation appliquée à chaque frame.
        frame_stride: écart (en frames) entre deux frames de la fenêtre.
    """

    def __init__(
        self,
        csv_path,
        root_dir,
        split="train",
        sequence_length=3,
        transform=None,
        frame_stride=1,
    ):
        self.root_dir = Path(root_dir)
        self.sequence_length = sequence_length
        self.frame_stride = frame_stride

        if frame_stride < 1:
            raise ValueError("frame_stride doit être positif")

        if sequence_length < 1:
            raise ValueError("sequence_length doit être positif")

        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            rows = [
                row for row in csv.DictReader(f)
                if row["split"] == split
            ]

        # Regrouper les images par vidéo et circuit
        # groups[(video, piste)] = {indice de frame: ligne CSV}
        groups = defaultdict(dict)

        for row in rows:
            if not row["piste"]:
                raise ValueError("Circuit manquant")

            key = (row["video_id"], row["piste"])
            index = self.frame_index(row["image_path"])

            if index in groups[key]:
                raise ValueError(f"Frame dupliquée : {key}, {index}")

            groups[key][index] = row

        # Construire les fenêtres temporelles
        self.samples = []

        for frames in groups.values():
            for index in sorted(frames):

                # Première frame de la fenêtre : (T-1) pas de `stride`
                # avant la frame cible.
                first_index = index - (
                    sequence_length - 1
                ) * frame_stride

                # Indices effectivement fournis au modèle
                indices = range(
                    first_index,
                    index + 1,
                    frame_stride,
                )

                # Vérifier la continuité de toute la fenêtre
                # (frames intermédiaires comprises) : pas de trou autorisé.
                if not all(
                    i in frames
                    for i in range(first_index, index + 1)
                ):
                    continue

                sequence = [frames[i] for i in indices]

                self.samples.append(sequence)

        if not self.samples:
            raise ValueError("Aucune séquence valide")

        # Ligne cible (dernière frame) de chaque fenêtre
        self.rows = [
            sequence[-1] for sequence in self.samples
        ]

        print(f"Split : {split}")
        print(f"Images originales : {len(rows)}")
        print(f"Séquences valides : {len(self.samples)}")
        print(
            "Distribution :",
            dict(Counter(r["label"] for r in self.rows))
        )

    @staticmethod
    def frame_index(image_path):
        """Indice numérique en fin de nom de fichier (ghosts_00229 -> 229)."""
        stem = Path(image_path).stem
        match = re.search(r"(\d+)$", stem)

        if match is None:
            raise ValueError(f"Indice introuvable : {image_path}")

        return int(match.group(1))

    def __len__(self):
        """Nombre de fenêtres valides."""
        return len(self.samples)

    def __getitem__(self, idx):
        """Renvoie (tenseur [T,C,H,W] dans l'ordre chronologique, label)."""

        sequence = self.samples[idx]
        images = []

        for row in sequence:
            path = self.root_dir / row["image_path"]

            with Image.open(path) as image:
                image = image.convert("RGB")
                images.append(self.transform(image))

        # Empiler les images selon la dimension temporelle
        images = torch.stack(images, dim=0)

        # Utiliser le label de la dernière frame
        label = LABEL_TO_ID[sequence[-1]["label"]]

        return images, label
