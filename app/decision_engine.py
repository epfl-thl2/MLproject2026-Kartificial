"""Decision Engine : transforme le flux de prédictions (5 Hz) en annonces rares et stables.

Une prédiction par image n'est pas une annonce : le modèle oscille d'une image à
l'autre. Le moteur lisse les probabilités, exige une décision confiante et
répétée, n'annonce que les changements de direction et respecte un délai
minimal entre deux annonces pour ne jamais couper une phrase.
"""
from collections import deque
from dataclasses import dataclass

from app.prediction import CLASSES, Prediction


@dataclass
class DecisionConfig:
    window: int = 3                 # prédictions moyennées (3 = 0,6 s à 5 Hz)
    min_confidence: float = 0.6     # probabilité lissée minimale pour décider
    min_consecutive: int = 2        # décisions identiques d'affilée avant d'annoncer
    cooldown_s: float = 1.5         # délai minimal entre deux annonces
    announce_straight: bool = True  # dire « tout droit » en sortie de virage
    max_gap_s: float = 1.0          # au-delà, le flux est considéré interrompu et l'historique est vidé

    @classmethod
    def direct(cls, announce_straight: bool = True) -> "DecisionConfig":
        """Décision de P2 telle quelle : chaque changement de label est annoncé, sans filtrage."""
        return cls(window=1, min_confidence=0.0, min_consecutive=1, cooldown_s=0.0,
                   announce_straight=announce_straight)


@dataclass(frozen=True)
class Announcement:
    timestamp_s: float
    label: str
    confidence: float


class DecisionEngine:
    def __init__(self, config: DecisionConfig | None = None):
        self.config = config or DecisionConfig()
        self.reset()

    def reset(self):
        self._history = deque(maxlen=self.config.window)
        self._candidate = None
        self._count = 0
        self._current = "STRAIGHT"
        self._last_announce_s = float("-inf")
        self._last_timestamp_s = None

    def update(self, prediction: Prediction) -> Announcement | None:
        """Ajoute une prédiction ; renvoie une annonce à prononcer, ou None."""
        cfg = self.config
        t = prediction.timestamp_s
        if self._last_timestamp_s is not None and t - self._last_timestamp_s > cfg.max_gap_s:
            self._history.clear()
            self._candidate, self._count = None, 0
        self._last_timestamp_s = t
        self._history.append(prediction.probabilities)

        smoothed = [sum(p[i] for p in self._history) / len(self._history) for i in range(3)]
        best = max(range(3), key=smoothed.__getitem__)
        label, confidence = CLASSES[best], smoothed[best]

        if confidence < cfg.min_confidence:
            self._candidate, self._count = None, 0
            return None
        if label == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = label, 1

        if (self._count < cfg.min_consecutive or label == self._current
                or t - self._last_announce_s < cfg.cooldown_s):
            return None
        self._current = label
        if label == "STRAIGHT" and not cfg.announce_straight:
            return None
        self._last_announce_s = t
        return Announcement(t, label, confidence)
