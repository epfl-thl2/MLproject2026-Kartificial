"""Confirmation over consecutive observations from distinct frames."""

from .core import UNKNOWN, Detection


class RankConfirmation:
    def __init__(self, frames: int = 3):
        if frames < 1:
            raise ValueError("Il faut au moins une image de confirmation.")
        self.frames = frames
        self.reset()

    def reset(self) -> None:
        self.confirmed = UNKNOWN
        self._candidate = UNKNOWN
        self._count = 0

    def update(self, detection: Detection) -> int | None:
        rank = detection.rank
        if rank == UNKNOWN:
            self._candidate, self._count = UNKNOWN, 0
            return None
        if rank != self._candidate:
            self._candidate, self._count = rank, 0
        self._count = min(self.frames, self._count + 1)
        if self._count == self.frames and rank != self.confirmed:
            self.confirmed = rank
            return rank
        return None
