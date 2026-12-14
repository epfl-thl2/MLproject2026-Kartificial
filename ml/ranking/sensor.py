"""Thread-safe, two-observation ranking sensor with explicit freshness."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Literal

from .core import SAMPLES, UNKNOWN, Detection, manifest
from .edge_v2 import EdgeRankRecognizer

MAX_AGE = 0.6
RANK_SENSOR_HZ = 8
RANK_SENSOR_CONFIRM_FRAMES = 2
_INVENTORY_SHA256 = "cdd1f27b2c40a5cd60b1a282543520f5154281439fbe7db4e5d7cff8e6106d44"
Status = Literal["waiting", "pending", "valid", "transition", "unknown", "interrupted", "stale"]


def _verify_train_bank(root: Path) -> None:
    # Allow the same manifest to be checked out with LF or CRLF.
    inventory = (root / "inventory.csv").read_bytes().replace(b"\r\n", b"\n")
    if sha256(inventory).hexdigest() != _INVENTORY_SHA256:
        raise ValueError(f"Inventaire Ranking V3 modifié : {root / 'inventory.csv'}")
    for row in manifest(root):
        if row["split"] == "train":
            template = root / row["path"]
            if sha256(template.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Template Ranking V3 modifié : {template}")


@dataclass(frozen=True)
class RankReading:
    rank: int
    confidence: float
    timestamp: float


@dataclass(frozen=True)
class RankState:
    current: RankReading | None
    last_confirmed: RankReading | None
    status: Status

    @property
    def valid(self) -> bool:
        return self.current is not None


class RankSensor:
    """Observe distinct frames and expose the current rank independently of speech."""

    def __init__(self, detector, *, max_age=MAX_AGE, clock=monotonic):
        if not isfinite(max_age) or max_age <= 0:
            raise ValueError("max_age doit être strictement positif et fini.")
        self.detector = detector
        self.max_age = max_age
        self._clock = clock
        self._lock = Lock()
        self._generation = 0
        self._barrier = -float("inf")
        self._latest = None
        self._last_confirmed = None
        self._candidate = UNKNOWN
        self._status: Status = "waiting"

    @classmethod
    def load(cls, *, samples_dir=SAMPLES, max_age=MAX_AGE, clock=monotonic):
        samples_dir = Path(samples_dir)
        _verify_train_bank(samples_dir)
        detector = EdgeRankRecognizer.load(samples_dir, signal="hybrid", threshold=0.50, margin=0.06)
        return cls(detector, max_age=max_age, clock=clock)

    def reset(self) -> None:
        """Begin a new capture session, discarding history and in-flight work."""
        with self._lock:
            self._invalidate("waiting")
            self._last_confirmed = None

    def interrupt(self) -> None:
        """Invalidate the current rank while preserving the last confirmed reading."""
        with self._lock:
            self._invalidate("interrupted")

    def _invalidate(self, status: Status, *, captured_at: float | None = None) -> None:
        self._generation += 1
        self._barrier = self._clock() if captured_at is None else captured_at
        self._latest = None
        self._candidate = UNKNOWN
        self._status = status

    def _admissible(self, timestamp: float, now: float) -> bool:
        return (isfinite(timestamp) and timestamp >= self._barrier
                and 0 <= now - timestamp < self.max_age
                and (self._latest is None or timestamp > self._latest))

    def _snapshot(self, now: float) -> RankState:
        if self._latest is not None and not 0 <= now - self._latest < self.max_age:
            return RankState(None, self._last_confirmed, "stale")
        current = self._last_confirmed if self._status == "valid" else None
        return RankState(current, self._last_confirmed, self._status)

    def snapshot(self) -> RankState:
        """Read an immutable, freshness-checked snapshot without waiting for inference."""
        with self._lock:
            return self._snapshot(self._clock())

    def _observe(self, detection: Detection, timestamp: float, now: float) -> None:
        consecutive = self._latest is not None and 0 <= now - self._latest < self.max_age
        self._latest = timestamp
        rank = detection.rank
        if rank == UNKNOWN or not (1 <= rank <= 12 and 0 <= detection.confidence <= 1):
            self._candidate = UNKNOWN
            self._status = "unknown"
            return
        if consecutive and rank == self._candidate:
            self._last_confirmed = RankReading(rank, detection.confidence, timestamp)
            self._status = "valid"
        else:
            historical = self._last_confirmed
            self._status = "transition" if historical and rank != historical.rank else "pending"
        self._candidate = rank

    def observe(self, detection: Detection, captured_at: float) -> RankState:
        """Publish a result computed elsewhere, using a capture timestamp in the sensor clock."""
        with self._lock:
            now = self._clock()
            if self._admissible(captured_at, now):
                self._observe(detection, captured_at, now)
            return self._snapshot(now)

    def update(self, frame, captured_at: float, *, roi=False, discontinuity=False) -> RankState:
        """Run V2 on a rectified game frame or a pre-extracted HUD ROI."""
        with self._lock:
            now = self._clock()
            if not self._admissible(captured_at, now):
                return self._snapshot(now)
            if discontinuity:
                self._invalidate("interrupted", captured_at=captured_at)
            generation = self._generation
        predict = self.detector.predict_roi if roi else self.detector.predict
        detection = predict(frame)
        with self._lock:
            now = self._clock()
            if generation == self._generation and self._admissible(captured_at, now):
                self._observe(detection, captured_at, now)
            return self._snapshot(now)
