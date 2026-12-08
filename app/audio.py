"""Sortie vocale non bloquante.

Les phrases sont synthétisées une seule fois en fichiers audio (`say` de macOS),
puis jouées avec `afplay` dans un processus séparé : la boucle de prédiction
n'attend jamais la voix. Une nouvelle annonce interrompt la précédente, car
l'information la plus récente est la plus utile au joueur.
"""
import shutil
import subprocess
from pathlib import Path

PHRASES = {"LEFT": "Left", "STRAIGHT": "Straight", "RIGHT": "Right"}
DEFAULT_CACHE = Path(__file__).resolve().parent / ".audio_cache"


class MacVoice:
    def __init__(self, voice: str = "Samantha", rate: int = 220, cache_dir: Path = DEFAULT_CACHE):
        if not (shutil.which("say") and shutil.which("afplay")):
            raise RuntimeError("`say` et `afplay` sont introuvables (macOS requis) ; utiliser --no-audio")
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._clips = {}
        for label, text in PHRASES.items():
            path = cache_dir / f"{voice}_{rate}_{text}.aiff"
            if not path.exists():
                subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(path), text], check=True)
            self._clips[label] = path
        self._process = None

    def speak(self, label: str):
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
        self._process = subprocess.Popen(["afplay", str(self._clips[label])])

    def close(self):
        if self._process is not None:
            self._process.wait()


class PrintVoice:
    """Remplace la voix par un affichage (tests, machine sans audio)."""

    def speak(self, label: str):
        print(f"  [voix] {PHRASES[label]}")

    def close(self):
        pass
