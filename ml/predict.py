
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from ml.train import create_model


class MarioKartPredictor:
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

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        input_size = tuple(
            checkpoint.get("input_size", [224, 224])
        )

        self.model = create_model(pretrained=False)
        self.model.load_state_dict(
            checkpoint["model_state"]
        )
        self.model.to(self.device)
        self.model.eval()

        self.label_to_id = checkpoint["label_to_id"]

        # Vérifier l'interface du modèle
        required = {"LEFT", "STRAIGHT", "RIGHT"}

        if set(self.label_to_id) != required:
            raise ValueError(
                "Le checkpoint doit contenir "
                "LEFT, STRAIGHT et RIGHT."
            )

        self.transform = transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=checkpoint["mean"],
                std=checkpoint["std"],
            ),
        ])

    @torch.inference_mode()
    def predict(self, image, timestamp_s):
        """
        image: image PIL
        timestamp_s: temps de la frame en secondes

        Retourne un dictionnaire compatible avec P3.
        """
        image = image.convert("RGB")

        tensor = self.transform(image)
        tensor = tensor.unsqueeze(0).to(self.device)

        logits = self.model(tensor)

        probabilities = torch.softmax(
            logits, dim=1
        )[0].cpu().tolist()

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
        )

    print(json.dumps(result, indent=2))
