"""Sources de prédictions interchangeables pour le Decision Engine.

Chaque source produit des couples (Prediction, vrai label ou None) à 5 Hz :
  - `simulated` : scénario scripté + bruit, pour développer sans modèle ;
  - `replay_csv` : relit un CSV de prédictions produit par P2 (`python -m ml.d3 video --csv`).
"""
import csv
import random
from pathlib import Path

from app.prediction import CLASSES, Prediction

FPS = 5

# Une course fictive : (direction, durée en secondes).
DEFAULT_SCENARIO = [
    ("STRAIGHT", 4), ("LEFT", 2.4), ("STRAIGHT", 3), ("RIGHT", 1.8), ("STRAIGHT", 1.2),
    ("RIGHT", 2.2), ("STRAIGHT", 5), ("LEFT", 3), ("STRAIGHT", 2), ("LEFT", 1.6), ("STRAIGHT", 3),
]


def simulated(scenario=DEFAULT_SCENARIO, accuracy: float = 0.8, seed: int = 0):
    """Le vrai label est prédit avec la probabilité `accuracy` ; sinon une autre classe."""
    rng = random.Random(seed)
    t = 0.0
    for truth, duration in scenario:
        for _ in range(round(duration * FPS)):
            predicted = truth if rng.random() < accuracy else rng.choice([c for c in CLASSES if c != truth])
            top = rng.uniform(0.5, 0.95)
            rest = rng.uniform(0, 1 - top)
            others = [rest, 1 - top - rest]
            probabilities = tuple(top if c == predicted else others.pop() for c in CLASSES)
            yield Prediction(round(t, 3), probabilities), truth
            t += 1 / FPS


def replay_csv(path: Path):
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            yield Prediction.from_dict(row), None
