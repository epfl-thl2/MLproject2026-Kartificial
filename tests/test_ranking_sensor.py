"""Portable Ranking Sensor V3 tests on the published runtime bank."""

import hashlib
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from ml.ranking import RANK_SENSOR_CONFIRM_FRAMES, RANK_SENSOR_HZ, UNKNOWN, Detection, RankSensor, crop_rank
from ml.ranking.core import RANK_BOX, SAMPLES, manifest, read_image
from ml.ranking.feed import CameraRankFeed, rank_roi


def fullscreen(sample):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    x0, y0, x1, y1 = RANK_BOX
    frame[y0:y1, x0:x1] = read_image(SAMPLES / sample)
    return frame


class SensorStateTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.detector = Mock()
        self.sensor = RankSensor(self.detector, clock=lambda: self.now)

    def observe(self, rank, time, confidence=.8):
        self.now = time
        return self.sensor.observe(Detection(rank, confidence), time)

    def test_all_ranks_confirm_on_two_distinct_frames(self):
        for rank in range(1, 13):
            with self.subTest(rank=rank):
                first = self.observe(rank, rank, .75)
                self.assertFalse(first.valid)
                if rank > 1:
                    self.assertEqual(first.last_confirmed.rank, rank - 1)
                duplicate = self.sensor.observe(Detection(rank, .95), self.now)
                self.assertFalse(duplicate.valid)
                current = self.observe(rank, rank + .2, .83).current
                self.assertEqual((current.rank, current.confidence, current.timestamp),
                                 (rank, .83, rank + .2))
                refreshed = self.observe(rank, rank + .3, .88).current
                self.assertEqual((refreshed.confidence, refreshed.timestamp), (.88, rank + .3))

    def test_unknown_transition_and_timeout_keep_history_only(self):
        self.observe(7, 1)
        self.observe(7, 1.2)
        self.assertEqual(self.observe(10, 1.4).status, "transition")
        after_unknown = self.observe(UNKNOWN, 1.6)
        self.assertEqual(after_unknown.status, "unknown")
        self.assertEqual(after_unknown.last_confirmed.rank, 7)
        self.assertFalse(self.observe(10, 1.8).valid)
        self.assertTrue(self.observe(10, 2.0).valid)
        self.now = 2.8
        stale = self.sensor.snapshot()
        self.assertEqual(stale.status, "stale")
        self.assertIsNone(stale.current)
        self.assertEqual(stale.last_confirmed.timestamp, 2.0)
        self.assertFalse(self.sensor.observe(Detection(10, .99), 2.0).valid)
        self.assertFalse(self.observe(10, 2.8).valid)
        self.assertTrue(self.observe(10, 3.0).valid)

    def test_late_results_cannot_bridge_expiry(self):
        self.observe(7, 1.0)
        self.now = 1.7
        delayed = self.sensor.observe(Detection(7, .9), 1.45)
        self.assertFalse(delayed.valid)
        self.assertFalse(self.sensor.observe(Detection(7, .9), 1.38).valid)
        self.assertTrue(self.observe(7, 1.8).valid)

    def test_interrupt_during_inference_discards_old_capture(self):
        self.observe(7, 1.0)
        self.observe(7, 1.2)
        started, finish = threading.Event(), threading.Event()

        def predict(_):
            started.set()
            finish.wait(2)
            return Detection(10, .9)

        self.detector.predict.side_effect = predict
        self.now = 1.4
        worker = threading.Thread(target=self.sensor.update, args=(None, 1.4))
        worker.start()
        try:
            self.assertTrue(started.wait(2))
            self.assertEqual(self.sensor.snapshot().current.rank, 7)
            self.now = 1.5
            self.sensor.interrupt()
            self.assertEqual(self.sensor.snapshot().status, "interrupted")
        finally:
            finish.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertIsNone(self.sensor.snapshot().current)
        self.assertEqual(self.sensor.snapshot().last_confirmed.rank, 7)
        self.assertFalse(self.observe(10, 1.6).valid)
        self.assertTrue(self.observe(10, 1.8).valid)
        self.sensor.reset()
        self.assertIsNone(self.sensor.snapshot().last_confirmed)


class SensorIntegrationTests(unittest.TestCase):
    def test_shipped_bank_has_61_images_and_keeps_v2_unchanged(self):
        rows = [row for row in manifest() if row["split"] == "train"]
        self.assertEqual(len(rows), 61)
        self.assertEqual({int(row["rank"]) for row in rows}, set(range(1, 13)))
        self.assertEqual({path.relative_to(SAMPLES).as_posix() for path in SAMPLES.rglob("*.jpg")},
                         {row["path"] for row in rows})
        checksums = {
            "core.py": "9139f42a934555f929a1ef9385f02615c2a888d80088f7fb25b8acfd2d24c5b7",
            "edge_v2.py": "d9374ccdcab76a4d7f774e4c8912fb5a01abf2919c3e96ecfadba518756c6989",
            "color.py": "d9cdbc106b0091eba90393de3085f80ad5365a51af0b845fe82980963ddf2f1c",
        }
        for name, expected in checksums.items():
            content = (SAMPLES.parent / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(content).hexdigest(), expected)
        detector = RankSensor.load().detector
        self.assertEqual(detector.predict(fullscreen("12/wa_0565.jpg")).rank, 12)
        self.assertEqual(detector.predict(np.zeros((1080, 1920, 3), np.uint8)).rank, UNKNOWN)

    def test_load_fails_on_modified_reference(self):
        reference = next(row["path"] for row in manifest() if row["split"] == "train")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "samples"
            shutil.copytree(SAMPLES, root)
            (root / reference).write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "Template Ranking V3"):
                RankSensor.load(samples_dir=root)

    def test_rectify_only_the_roi(self):
        frame = fullscreen("12/wa_0565.jpg")
        transform = np.float64([[1, .01, -12], [.02, 1, -17], [0, 0, 1]])
        expected = crop_rank(cv2.warpPerspective(frame, transform, (1920, 1080)))
        roi = rank_roi(frame, transform)
        self.assertEqual(expected.shape, roi.shape)
        self.assertLess(np.abs(roi.astype(float) - expected).mean(), .05)

    def test_standalone_feed_confirms_seven_and_ten_at_eight_hz(self):
        now = 10.0
        sensor = RankSensor.load(clock=lambda: now)
        latest = None
        updated = threading.Event()
        update = sensor.update

        def notify(*args, **kwargs):
            try:
                return update(*args, **kwargs)
            finally:
                updated.set()

        sensor.update = notify
        feed = CameraRankFeed(sensor, lambda: latest)
        self.assertEqual(RANK_SENSOR_CONFIRM_FRAMES, 2)
        self.assertEqual(RANK_SENSOR_HZ, 8)
        self.assertEqual(feed.period, .125)
        seven = fullscreen("7/wa_0644.jpg")
        ten = fullscreen("10/wa_tenth_5812.jpg")
        feed.start()
        try:
            for i, (frame, rank, epoch) in enumerate(((seven, None, 0), (seven, 7, 0),
                                                     (seven, None, 1), (seven, 7, 1),
                                                     (ten, None, 1), (ten, 10, 1))):
                updated.clear()
                now = 10 + i * feed.period
                latest = frame, now, epoch, None
                self.assertTrue(updated.wait(2))
                reading = sensor.snapshot().current
                self.assertEqual(reading.rank if reading else None, rank)
        finally:
            feed.stop()
            feed.join(2)
        self.assertFalse(feed.is_alive())
        self.assertIsNone(sensor.snapshot().current)
        self.assertEqual(sensor.snapshot().last_confirmed.rank, 10)


if __name__ == "__main__":
    unittest.main()
