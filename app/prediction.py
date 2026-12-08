"""Format commun des prédictions du modèle D3 (DINOv2) de P2.

Formats acceptés :
  - sortie de `D3.predict` / `D3.stream` : {"timestamp_s", "label", "probabilities": {"LEFT", "STRAIGHT", "RIGHT"}}
  - ligne du CSV de `python -m ml.d3 video` : colonnes timestamp_s, prediction, LEFT, STRAIGHT, RIGHT
"""
from dataclasses import dataclass

CLASSES = ("LEFT", "STRAIGHT", "RIGHT")


@dataclass(frozen=True)
class Prediction:
    timestamp_s: float
    probabilities: tuple[float, float, float]

    @property
    def label(self) -> str:
        return CLASSES[max(range(3), key=self.probabilities.__getitem__)]

    @classmethod
    def from_dict(cls, data: dict) -> "Prediction":
        source = data.get("probabilities", data)
        return cls(float(data["timestamp_s"]), tuple(float(source[c]) for c in CLASSES))
