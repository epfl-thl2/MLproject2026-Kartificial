"""Sources de prédictions interchangeables pour le Decision Engine.

Chaque source produit des couples (Prediction, vrai label ou None) à 5 Hz :
  - `simulated` : scénario scripté + bruit, pour développer sans modèle ;
  - `replay_csv` : relit un CSV de prédictions produit par P2 (`python -m ml.d3 video --csv`) ;
  - `d3_live` : fait tourner le modèle D3 de P2 sur une vidéo ou une caméra.
"""
import csv
import random
import time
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


def _crop(bgr, box):
    """Découpe (x0, y0, x1, y1) ; les parties hors de l'image (ex. y0 < 0 si la caméra a coupé le haut de l'écran) sont noires."""
    import cv2

    x0, y0, x1, y1 = box
    h, w = bgr.shape[:2]
    pad = cv2.copyMakeBorder(bgr, max(-y0, 0), max(y1 - h, 0), max(-x0, 0), max(x1 - w, 0),
                             cv2.BORDER_CONSTANT, value=0)
    ox, oy = max(-x0, 0), max(-y0, 0)
    return pad[y0 + oy:y1 + oy, x0 + ox:x1 + ox]


def _frames(capture, is_camera, crop=None):
    """(secondes depuis le début, image PIL RGB) ; horloge réelle pour une caméra, position pour un fichier."""
    import cv2
    from PIL import Image

    start = time.monotonic()
    last_tick = -1
    while True:
        if not capture.grab():
            return
        t = time.monotonic() - start if is_camera else capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        tick = int(max(t, 0.0) * FPS + 1e-9)
        if tick == last_tick:
            continue
        last_tick = tick
        ok, bgr = capture.retrieve()
        if not ok:
            return
        if crop is not None:
            bgr = _crop(bgr, crop)
        yield max(t, 0.0), Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def d3_live(video: str, *, mask: str, geometry: str = "auto", device: str = "cpu", crop=None):
    """`video` : chemin d'un fichier, ou numéro de caméra ("0", "1"…). `mask` : ghosts ou nml (masque du kart de P2).

    `crop` : (x0, y0, x1, y1) de la zone de jeu en pixels, si l'image contient des bandes noires ou un bureau.
    """
    import cv2
    from ml.d3 import D3

    is_camera = video.isdigit()
    capture = cv2.VideoCapture(int(video) if is_camera else video)
    if not capture.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir {video!r}")
    if is_camera:
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    model = D3.load(device=device)
    try:
        for result in model.stream(_frames(capture, is_camera, crop), source=mask, geometry=geometry):
            yield Prediction.from_dict(result), None
    finally:
        capture.release()
