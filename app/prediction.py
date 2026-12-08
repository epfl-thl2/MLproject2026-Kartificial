"""Format commun des prédictions reçues de P2, quel que soit le modèle.

Formats acceptés :
  - ResNet18 (`ml.predict`) : {"timestamp_s", "left", "straight", "right", "checkpoint"}
  - D3 (`ml.d3`, predict/stream) : {"timestamp_s", "label", "probabilities": {"LEFT", "STRAIGHT", "RIGHT"}}
  - CSV de `python -m ml.d3 video` : colonnes timestamp_s, prediction, LEFT, STRAIGHT, RIGHT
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
        if "probabilities" in data:
            source = data["probabilities"]
        elif all(c in data for c in CLASSES):
            source = data
        else:
            source = {c: data[c.lower()] for c in CLASSES}
        return cls(float(data["timestamp_s"]), tuple(float(source[c]) for c in CLASSES))
