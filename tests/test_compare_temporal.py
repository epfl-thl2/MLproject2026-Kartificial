"""Tests des vérifications de fenêtres de ml.compare_temporal."""
import unittest

from ml.compare_temporal import verify_windows
from tests.test_sequence_dataset import build, write_csv

import tempfile
from pathlib import Path


class VerifyWindowsTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name) / "seq.csv"
        items = [("v", "c0", i, "STRAIGHT", "val") for i in range(10)]
        write_csv(path, items)
        self.frames = {("v", "c0", i) for i in range(10)}
        self.ds1 = build(path, split="val", frame_stride=1)
        self.ds2 = build(path, split="val", frame_stride=2)

    def test_accepts_matching_stride(self):
        self.assertIn("écart constant = 1", verify_windows(self.ds1, 1, self.frames))
        self.assertIn("écart constant = 2", verify_windows(self.ds2, 2, self.frames))

    def test_rejects_wrong_declared_stride(self):
        with self.assertRaises(RuntimeError):
            verify_windows(self.ds2, 1, self.frames)
        with self.assertRaises(RuntimeError):
            verify_windows(self.ds1, 2, self.frames)

    def test_rejects_missing_intermediate_frame(self):
        frames = self.frames - {("v", "c0", 3)}
        with self.assertRaises(RuntimeError):
            verify_windows(self.ds2, 2, frames)


if __name__ == "__main__":
    unittest.main()
