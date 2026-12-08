"""Interface de prédiction statique pour P3 : image PIL -> scores JSON.

`MarioKartPredictor` charge un checkpoint statique (ResNet18 ou
EfficientNet-B0 ; l'architecture est lue dans le checkpoint, les anciens
checkpoints sans clé sont des ResNet18), utilise le redimensionnement et la
normalisation SAUVEGARDÉS dans le checkpoint, passe le modèle en `eval()` et
renvoie les scores softmax des trois classes.

Contrat JSON avec P3 (EXACTEMENT 5 champs, ne pas l'enrichir sans accord) :
    {"timestamp_s": float, "left": float, "straight": float,
     "right": float, "checkpoint": str}
`timestamp_s` est fourni par l'appelant (le CNN n'a pas d'horloge) ;
`checkpoint` est un identifiant de version pour tracer les résultats. Les
scores sont des sorties softmax, pas des probabilités calibrées.

Ne gère que les modèles statiques (pas le modèle temporel) et une image à la
fois ; un modèle anticipatif (horizon > 0) se charge de la même façon mais ses
scores ne désignent pas la direction à l'instant de l'image.

Utilisation :
    python -m ml.predict --checkpoint runs/full_v1_baseline/best_model.pt \
      --image image.jpg --timestamp-s 12.4
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from ml.kart_mask import mask_rgb_image
from ml.train import create_model_from_checkpoint


class MarioKartPredictor:
    """Charge un checkpoint une fois, puis prédit image par image.

    Args:
        checkpoint_path: chemin du best_model.pt.
        checkpoint_id: identifiant de version renvoyé dans le JSON.
        device: "cuda"/"cpu" ; None choisit CUDA si disponible.
    """

    def __init__(
        self,
        checkpoint_path,
        checkpoint_id="resnet18-v1",
        device=None,
    ):
        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.checkpoint_id = checkpoint_id

        # weights_only=True : n'exécute pas de code arbitraire du fichier
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        self.mask_kart = checkpoint.get("mask_kart", False)
        if self.mask_kart is not True and self.mask_kart is not False:
            raise ValueError(f"Masque de kart non supporté : {self.mask_kart!r}")
        # Anciens checkpoints : taille 224x224 par défaut
        input_size = tuple(
            checkpoint.get("input_size", [224, 224])
        )

        # Pas de téléchargement de poids ImageNet : tout est dans le .pt
        self.model = create_model_from_checkpoint(checkpoint)
        self.model.to(self.device)
        self.model.eval()  # Dropout / BatchNorm en mode inférence

        self.label_to_id = checkpoint["label_to_id"]

        # Vérifier l'interface du modèle
        required = {"LEFT", "STRAIGHT", "RIGHT"}

        if set(self.label_to_id) != required:
            raise ValueError(
                "Le checkpoint doit contenir "
                "LEFT, STRAIGHT et RIGHT."
            )

        # Même prétraitement qu'à l'entraînement (valeurs du checkpoint)
        self.transform = transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=checkpoint["mean"],
                std=checkpoint["std"],
            ),
        ])

    @torch.inference_mode()
    def predict(self, image, timestamp_s, video="ghosts"):
        """
        image: image PIL
        timestamp_s: temps de la frame en secondes
        video: identifiant de la vidéo source pour choisir le masque

        Retourne un dictionnaire compatible avec P3.
        """
        image = image.convert("RGB")
        if self.mask_kart:
            image = mask_rgb_image(image, video)

        # [C,H,W] -> [1,C,H,W] : un batch d'une seule image
        tensor = self.transform(image)
        tensor = tensor.unsqueeze(0).to(self.device)

        logits = self.model(tensor)

        # Softmax -> scores dont la somme vaut 1
        probabilities = torch.softmax(
            logits, dim=1
        )[0].cpu().tolist()

        # Les indices sont lus via label_to_id (jamais codés en dur)
        return {
            "timestamp_s": float(timestamp_s),
            "left": float(
                probabilities[self.label_to_id["LEFT"]]
            ),
            "straight": float(
                probabilities[self.label_to_id["STRAIGHT"]]
            ),
            "right": float(
                probabilities[self.label_to_id["RIGHT"]]
            ),
            "checkpoint": self.checkpoint_id,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--video", help="Identifiant de la vidéo source pour le masque.")
    parser.add_argument("--timestamp-s", type=float, required=True)
    parser.add_argument(
        "--checkpoint-id",
        default="resnet18-v1",
    )

    args = parser.parse_args()

    predictor = MarioKartPredictor(
        checkpoint_path=args.checkpoint,
        checkpoint_id=args.checkpoint_id,
    )

    with Image.open(args.image) as image:
        result = predictor.predict(
            image,
            timestamp_s=args.timestamp_s,
            video=args.video or Path(args.image).parent.name,
        )

    print(json.dumps(result, indent=2))
