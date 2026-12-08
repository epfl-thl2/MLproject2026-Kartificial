import unittest

from app.decision_engine import DecisionConfig, DecisionEngine
from app.prediction import Prediction

LEFT, STRAIGHT, RIGHT = (0.9, 0.05, 0.05), (0.05, 0.9, 0.05), (0.05, 0.05, 0.9)


def run(engine, sequence, start=0.0, step=0.2):
    out = []
    for i, probs in enumerate(sequence):
        a = engine.update(Prediction(round(start + i * step, 3), probs))
        if a is not None:
            out.append((a.timestamp_s, a.label))
    return out


class DecisionEngineTest(unittest.TestCase):
    def test_straight_at_start_is_silent(self):
        self.assertEqual(run(DecisionEngine(), [STRAIGHT] * 20), [])

    def test_turn_announced_once(self):
        announced = run(DecisionEngine(), [STRAIGHT] * 5 + [LEFT] * 10)
        self.assertEqual([label for _, label in announced], ["LEFT"])

    def test_single_noisy_frame_is_ignored(self):
        self.assertEqual(run(DecisionEngine(), [STRAIGHT] * 5 + [RIGHT] + [STRAIGHT] * 5), [])

    def test_low_confidence_is_ignored(self):
        unsure = (0.45, 0.35, 0.2)
        self.assertEqual(run(DecisionEngine(), [unsure] * 10), [])

    def test_exit_of_turn_says_straight(self):
        announced = run(DecisionEngine(), [LEFT] * 10 + [STRAIGHT] * 10)
        self.assertEqual([label for _, label in announced], ["LEFT", "STRAIGHT"])

    def test_no_straight_option(self):
        engine = DecisionEngine(DecisionConfig(announce_straight=False))
        announced = run(engine, [LEFT] * 10 + [STRAIGHT] * 10 + [LEFT] * 10)
        self.assertEqual([label for _, label in announced], ["LEFT", "LEFT"])

    def test_cooldown_delays_next_announcement(self):
        engine = DecisionEngine(DecisionConfig(cooldown_s=1.5))
        announced = run(engine, [LEFT] * 4 + [RIGHT] * 20)
        (t_left, _), (t_right, label) = announced
        self.assertEqual(label, "RIGHT")
        self.assertGreaterEqual(t_right - t_left, 1.5)

    def test_direct_mode_follows_every_change(self):
        engine = DecisionEngine(DecisionConfig.direct())
        announced = run(engine, [STRAIGHT, LEFT, LEFT, STRAIGHT, RIGHT])
        self.assertEqual([label for _, label in announced], ["LEFT", "STRAIGHT", "RIGHT"])

    def test_gap_in_stream_clears_history(self):
        engine = DecisionEngine()
        run(engine, [LEFT] * 1)
        self.assertIsNone(engine.update(Prediction(5.0, LEFT)))


class PredictionFormatTest(unittest.TestCase):
    def test_resnet_json(self):
        p = Prediction.from_dict({"timestamp_s": 1.2, "left": 0.1, "straight": 0.2, "right": 0.7, "checkpoint": "x"})
        self.assertEqual((p.timestamp_s, p.label), (1.2, "RIGHT"))

    def test_d3_dict(self):
        p = Prediction.from_dict({"timestamp_s": 0.4, "label": "LEFT",
                                  "probabilities": {"LEFT": 0.8, "STRAIGHT": 0.15, "RIGHT": 0.05}})
        self.assertEqual(p.label, "LEFT")

    def test_d3_csv_row(self):
        p = Prediction.from_dict({"timestamp_s": "0.2", "prediction": "STRAIGHT",
                                  "LEFT": "0.1", "STRAIGHT": "0.7", "RIGHT": "0.2"})
        self.assertEqual(p.probabilities, (0.1, 0.7, 0.2))


if __name__ == "__main__":
    unittest.main()
