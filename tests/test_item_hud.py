import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from demo_try.hud_item import ITEM_BOX, ItemAnnouncer, ItemDetector


class ItemDetectorTest(unittest.TestCase):
    @staticmethod
    def crop(color, disk=True):
        image = np.full((200, 200, 3), (110, 125, 140), dtype=np.uint8)
        if disk:
            cv2.circle(image, (100, 100), 88, (190, 190, 190), -1)
            cv2.circle(image, (100, 100), 83, (35, 35, 35), -1)
        for center in [(74, 113), (126, 113), (100, 74)]:
            cv2.circle(image, center, 24, color, -1)
        return image

    def test_ring_and_color_rule_out_false_matches(self):
        red, yellow = (15, 15, 240), (15, 190, 220)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Deliberately identical grayscale patterns for the two classes:
            # without color, the score margin cannot separate them.
            for label in ("triple_mushroom", "triple_banana"):
                (root / label).mkdir()
                cv2.imwrite(str(root / label / "ref.png"), self.crop(red))
            det = ItemDetector(root)
            self.assertEqual(det._predict_crop(self.crop(red), ITEM_BOX)["item"], "triple_mushroom")
            self.assertEqual(det._predict_crop(self.crop(yellow), ITEM_BOX)["item"], "triple_banana")
            missing = det._predict_crop(self.crop(yellow, disk=False), ITEM_BOX)
            self.assertTrue(missing["empty"])
            self.assertEqual(missing["reason"], "no_disk")
            self.assertIsNone(missing["item"])
            empty = det._predict_crop(self.crop((35, 35, 35)), ITEM_BOX)
            self.assertTrue(empty["empty"])
            self.assertEqual(empty["reason"], "empty_disk")
            self.assertIsNone(empty["item"])


class ItemAnnouncerTest(unittest.TestCase):
    def setUp(self):
        self.ann = ItemAnnouncer()

    def see(self, stamp, item=None, *, empty=False, tone=50):
        sig = np.full((400, 3), tone, dtype=np.uint8)
        return self.ann.observe({"item": item, "empty": empty, "signature": sig}, stamp)

    def test_roulette_labels_gaps_and_motion_cannot_confirm(self):
        sequence = [
            (0., "coin", 50), (.15, "coin", 50), (.30, None, 50),
            (.45, "coin", 50), (.60, "coin", 50), (.75, "coin", 150),
            (.90, "blue_shell", 50), (1.05, "coin", 50), (1.20, "lightning", 50),
            (1.35, "lightning", 50),
        ]
        for stamp, item, tone in sequence:
            with self.subTest(stamp=stamp):
                self.assertIsNone(self.see(stamp, item, tone=tone))
        self.assertEqual(self.see(1.50, "lightning"), "You got lightning.")
        self.assertIsNone(self.see(1.65, "lightning"))

    def test_duplicate_frames_and_long_gap_do_not_count(self):
        self.assertIsNone(self.see(0., "boo"))
        for _ in range(5):
            self.assertIsNone(self.see(0., "boo"))
        self.assertIsNone(self.see(.16, "boo"))
        self.assertIsNone(self.see(1., "boo"))
        self.assertIsNone(self.see(1.16, "boo"))
        self.assertEqual(self.see(1.32, "boo"), "You got a Boo.")

    def test_depleting_stack_is_silent_and_empty_rearms(self):
        self.assertIsNone(self.see(0., "triple_banana"))
        self.assertIsNone(self.see(.15, "triple_banana"))
        self.assertEqual(self.see(.30, "triple_banana"), "You got triple bananas.")
        self.assertTrue(self.ann.pending_is_current("item_triple_banana"))
        for stamp in (.45, .60, .75):
            self.assertIsNone(self.see(stamp, "double_banana"))
        for stamp in (.90, 1.05, 1.20):
            self.assertIsNone(self.see(stamp, "banana"))
        for stamp in (1.35, 1.60, 1.85, 2.10, 2.35, 2.60, 2.85, 3.10, 3.35):
            self.assertIsNone(self.see(stamp, empty=True))
            self.assertFalse(self.ann.pending_is_current("item_triple_banana"))
        self.assertIsNone(self.see(3.50, "banana"))
        self.assertIsNone(self.see(3.65, "banana"))
        self.assertEqual(self.see(3.80, "banana"), "You got a banana.")

    def test_long_icon_flash_does_not_repeat_the_same_item(self):
        for stamp in (0., .15, .30):
            phrase = self.see(stamp, "golden_mushroom")
        self.assertEqual(phrase, "You got a golden mushroom.")
        for stamp in (.55, .80, 1.05, 1.30, 1.55, 1.80, 2.05):
            self.assertIsNone(self.see(stamp, empty=True))
            self.assertFalse(self.ann.pending_is_current("item_golden_mushroom"))
        for stamp in (2.20, 2.35, 2.50):
            self.assertIsNone(self.see(stamp, "golden_mushroom"))

    def test_real_coin_can_be_announced_once(self):
        for stamp in (0., .14, .28):
            self.assertIsNone(self.see(stamp, "coin"))
        self.assertEqual(self.see(.42, "coin"), "You got a coin.")
        self.assertIsNone(self.see(.56, "coin"))
