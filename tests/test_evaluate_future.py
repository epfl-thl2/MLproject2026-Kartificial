"""Tests de ml.evaluate_future et des métadonnées d'horizon de ml.train."""
import unittest

import numpy as np

from ml.evaluate_future import anticipation_metrics
from ml.train import FRAME_RATE_FPS, detect_horizon, horizon_metadata


class AnticipationMetricsTests(unittest.TestCase):

    # indices :       0  1  2  3  4  5
    y_true = np.array([0, 1, 2, 1, 1, 0])
    current = np.array([0, 1, 1, 1, 0, 0])   # transitions : 2 et 4
    pred = np.array([0, 1, 2, 0, 1, 1])
    pistes = ["a", "a", "a", "b", "b", "b"]

    def metrics(self, pred):
        return anticipation_metrics(
            self.y_true, pred, self.current, self.pistes
        )

    def test_global_stable_and_transition(self):
        m = self.metrics(self.pred)
        self.assertEqual(m["n"], 6)
        self.assertAlmostEqual(m["accuracy"], 4 / 6)
        self.assertEqual(m["stable"], {"n": 4, "accuracy": 0.5})
        self.assertEqual(m["transition"], {"n": 2, "accuracy": 1.0})
        self.assertAlmostEqual(m["accuracy_vs_current_label"], 2 / 6)
        self.assertEqual(m["stable"]["n"] + m["transition"]["n"], m["n"])

    def test_per_piste(self):
        pp = self.metrics(self.pred)["per_piste"]
        self.assertEqual(pp["a"]["n"], 3)
        self.assertEqual(pp["a"]["accuracy"], 1.0)
        self.assertEqual(pp["b"]["accuracy"], 1 / 3)
        self.assertEqual(pp["b"]["stable"], {"n": 2, "accuracy": 0.0})
        self.assertEqual(pp["b"]["transition"], {"n": 1, "accuracy": 1.0})

    def test_oracle_persistence_is_perfect_on_stable_and_zero_on_transitions(self):
        m = self.metrics(self.current.copy())
        self.assertEqual(m["stable"]["accuracy"], 1.0)
        self.assertEqual(m["transition"]["accuracy"], 0.0)
        self.assertEqual(m["accuracy_vs_current_label"], 1.0)
        self.assertAlmostEqual(m["accuracy"], 4 / 6)

    def test_category_without_examples_gives_none(self):
        m = anticipation_metrics(
            np.array([0, 1]), np.array([0, 1]), np.array([0, 1]), ["a", "a"]
        )
        self.assertEqual(m["transition"], {"n": 0, "accuracy": None})

    def test_transition_pairs(self):
        t = self.metrics(self.pred)["transitions"]
        # idx 2 : STRAIGHT -> RIGHT (prédit RIGHT) ; idx 4 : LEFT -> STRAIGHT
        self.assertEqual(t["STRAIGHT->RIGHT"]["n"], 1)
        self.assertEqual(t["STRAIGHT->RIGHT"]["accuracy"], 1.0)
        self.assertEqual(t["STRAIGHT->RIGHT"]["kept_current_label"], 0.0)
        self.assertEqual(t["LEFT->STRAIGHT"]["n"], 1)
        self.assertEqual(t["STRAIGHT->LEFT"],
                         {"n": 0, "accuracy": None,
                          "predicted_as": {"LEFT": 0, "STRAIGHT": 0, "RIGHT": 0},
                          "kept_current_label": None})
        self.assertEqual(
            sum(v["n"] for v in t.values()),
            self.metrics(self.pred)["transition"]["n"],
        )

    def test_oracle_never_gets_a_transition_right(self):
        t = self.metrics(self.current.copy())["transitions"]
        for v in t.values():
            if v["n"]:
                self.assertEqual(v["accuracy"], 0.0)
                self.assertEqual(v["kept_current_label"], 1.0)

    def test_confusion_matrix_and_counts(self):
        m = self.metrics(self.pred)
        self.assertEqual(sum(map(sum, m["confusion_matrix"])), 6)
        self.assertEqual(
            sum(v["predicted"] for v in m["per_class"].values()), 6
        )


class HorizonMetadataTests(unittest.TestCase):

    def test_csv_without_horizon_is_immediate(self):
        self.assertEqual(detect_horizon([{"label": "LEFT"}]), 0)
        self.assertEqual(detect_horizon([]), 0)
        info = horizon_metadata(0)
        self.assertEqual(info["task"], "immediate")
        self.assertEqual(info["horizon_seconds"], 0)

    def test_csv_with_horizon(self):
        rows = [{"horizon_frames": "5"}, {"horizon_frames": "5"}]
        self.assertEqual(detect_horizon(rows), 5)
        info = horizon_metadata(5)
        self.assertEqual(info["task"], "anticipative")
        self.assertEqual(info["horizon_frames"], 5)
        self.assertEqual(info["fps"], 5)
        self.assertAlmostEqual(info["horizon_seconds"], 1.0)

    def test_two_frames_is_0_4_seconds_at_5_fps(self):
        self.assertEqual(FRAME_RATE_FPS, 5)
        self.assertAlmostEqual(horizon_metadata(2)["horizon_seconds"], 0.4)

    def test_mixed_horizons_rejected(self):
        with self.assertRaises(ValueError):
            detect_horizon([{"horizon_frames": "2"}, {"horizon_frames": "5"}])


if __name__ == "__main__":
    unittest.main()
