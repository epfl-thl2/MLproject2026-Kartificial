"""Place announcements: interval, specials, and the seventh-place SIUUU."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo_try"))

from hud_rank import RankAnnouncer
from ml.ranking.sensor import RankReading, RankState


class FakeSensor:
    def __init__(self):
        self.rank = None
        self.resets = 0

    def update(self, frame, captured_at):
        return self.snapshot()

    def snapshot(self):
        if self.rank is None:
            return RankState(None, None, "waiting")
        reading = RankReading(self.rank, 0.9, 0.0)
        return RankState(reading, reading, "valid")

    def reset(self):
        self.resets += 1
        self.rank = None


class SequenceRng:
    def __init__(self, values):
        self.values = list(values)

    def random(self):
        return self.values.pop(0)

    def uniform(self, low, high):
        return low


class RankVoiceTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.sensor = FakeSensor()
        self.frame = np.zeros((8, 8, 3), np.uint8)

    def announcer(self, rng):
        return RankAnnouncer(sensor=self.sensor, clock=lambda: self.now, rng=rng)

    def test_first_seventh_plays_siuu_once(self):
        ann = self.announcer(SequenceRng([0.9, 0.9]))
        self.sensor.rank = 7
        first = ann.update(self.frame, 0.0)
        self.assertEqual(first, "You're seventh… SIUUUU!")
        self.assertEqual(ann.last_voice_id, "rank_7_siuu")
        self.now = 25.0
        second = ann.update(self.frame, 25.0)
        self.assertEqual(second, "You're in seventh place.")
        self.assertEqual(ann.last_voice_id, "rank_7")

    def test_special_phrase_when_draw_is_under_one_third(self):
        ann = self.announcer(SequenceRng([0.1]))
        self.sensor.rank = 1
        phrase = ann.update(self.frame, 0.0)
        self.assertEqual(phrase, "First place! You're the king!")
        self.assertEqual(ann.last_voice_id, "rank_1_special")

    def test_waits_between_twenty_and_thirty_seconds(self):
        ann = self.announcer(SequenceRng([0.9]))
        self.sensor.rank = 4
        self.assertEqual(ann.update(self.frame, 0.0), "You're in fourth place.")
        self.now = 19.0
        self.assertIsNone(ann.update(self.frame, 19.0))
        self.now = 20.0
        self.assertEqual(ann.update(self.frame, 20.0), "You're in fourth place.")

    def test_reset_allows_siuu_again(self):
        ann = self.announcer(SequenceRng([0.9, 0.9]))
        self.sensor.rank = 7
        ann.update(self.frame, 0.0)
        ann.reset()
        self.sensor.rank = 7
        self.assertEqual(ann.update(self.frame, 1.0), "You're seventh… SIUUUU!")
        self.assertEqual(self.sensor.resets, 1)


if __name__ == "__main__":
    unittest.main()
