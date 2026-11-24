"""Tests de ml.prepare_future et ml.baseline_persistence."""
import argparse
import contextlib
import csv
import hashlib
import io
import tempfile
import unittest
from pathlib import Path

from ml import prepare_future as pf
from ml.baseline_persistence import persistence_baseline
from ml.sequence_dataset import MarioKartSequenceDataset
from tests.test_sequence_dataset import build, write_csv

REAL_CSV = Path("data/subsets/full_v1_temporal.csv")
CYCLE = ["LEFT", "STRAIGHT", "RIGHT", "STRAIGHT"]


def label_of(i):
    return CYCLE[i % len(CYCLE)]


def items(video, piste, start, stop, split, skip=()):
    return [
        (video, piste, i, label_of(i), split)
        for i in range(start, stop) if i not in skip
    ]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FutureRowsTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.src = self.dir / "source.csv"

    def prepare(self, data, horizon, splits=("train", "val")):
        write_csv(self.src, data)
        rows, _ = pf.read_source(self.src, set(splits))
        out, dropped = pf.generate_future_rows(rows, horizon)
        pf.verify_future_rows(out, rows, horizon)
        return rows, out, dropped

    def test_target_is_label_at_i_plus_h_and_input_is_frame_i(self):
        _, out, _ = self.prepare(items("v", "c0", 0, 12, "train"), 2)

        self.assertEqual(len(out), 10)
        for row in out:
            i = row["frame_index"]
            # entrée = frame i ; cible = label de la frame i+h
            self.assertEqual(pf.frame_index(row["image_path"]), i)
            self.assertEqual(row["target_frame_index"], i + 2)
            self.assertEqual(row["label"], label_of(i + 2))
            self.assertEqual(row["current_label"], label_of(i))
            self.assertEqual(
                pf.frame_index(row["target_image_path"]), i + 2
            )

    def test_no_future_image_is_ever_an_input(self):
        _, out, _ = self.prepare(items("v", "c0", 0, 12, "train"), 5)
        for row in out:
            self.assertGreater(
                pf.frame_index(row["target_image_path"]),
                pf.frame_index(row["image_path"]),
            )
            self.assertNotEqual(row["image_path"], row["target_image_path"])

    def test_sequence_dataset_context_never_exceeds_input_frame(self):
        data = items("v", "c0", 0, 15, "train")
        _, out, _ = self.prepare(data, 5)

        out_csv = self.dir / "future.csv"
        columns = ["image_path", "label", "split", "video_id", "piste"]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            w.writeheader()
            w.writerows(out)

        ds = build(out_csv, split="train", sequence_length=3)
        self.assertTrue(len(ds) > 0)
        for sequence, row in zip(ds.samples, ds.rows):
            idx = [pf.frame_index(r["image_path"]) for r in sequence]
            # La cible vient de i+5 mais le contexte s'arrête à i
            self.assertEqual(idx, [idx[-1] - 2, idx[-1] - 1, idx[-1]])
            self.assertEqual(row["label"], label_of(idx[-1] + 5))

    def test_never_crosses_circuit_boundary(self):
        # Indices continus entre deux circuits de la même vidéo
        data = (items("v", "c0", 0, 10, "train")
                + items("v", "c1", 10, 20, "train"))
        _, out, dropped = self.prepare(data, 2)

        self.assertEqual(len(out), 16)
        self.assertEqual({r["frame_index"] for r in out if r["piste"] == "c0"},
                         set(range(0, 8)))
        # frames 8 et 9 : cible 10/11 = autre circuit -> rejetées
        self.assertEqual(dropped[("train", "fin_de_circuit")], 4)
        for r in out:
            self.assertEqual(
                (r["piste"] == "c0"), r["target_frame_index"] < 10
            )

    def test_never_crosses_video_boundary(self):
        data = (items("v", "c0", 0, 8, "train")
                + items("w", "c0", 8, 16, "train"))
        _, out, _ = self.prepare(data, 3)
        for r in out:
            self.assertEqual(
                (r["video_id"] == "v"), r["target_frame_index"] < 8
            )

    def test_never_crosses_split_boundary(self):
        data = (items("v", "c0", 0, 8, "train")
                + items("w", "c0", 8, 16, "val"))
        _, out, _ = self.prepare(data, 3)
        self.assertEqual({r["split"] for r in out}, {"train", "val"})
        for r in out:
            self.assertEqual(
                (r["split"] == "train"), r["target_frame_index"] < 8
            )

    def test_video_in_two_splits_is_rejected(self):
        data = (items("v", "c0", 0, 6, "train")
                + items("v", "c1", 6, 12, "val"))
        write_csv(self.src, data)
        with self.assertRaises(ValueError):
            pf.read_source(self.src, {"train", "val"})

    def test_gap_in_intermediate_frame_drops_window(self):
        # h=5 ; frame 3 absente : toute fenêtre i..i+5 contenant 3 saute,
        # même si la frame cible i+5 existe.
        data = items("v", "c0", 0, 14, "train", skip={3})
        _, out, dropped = self.prepare(data, 5)

        for r in out:
            self.assertFalse(r["frame_index"] <= 3 <= r["target_frame_index"])
        self.assertEqual({r["frame_index"] for r in out}, {4, 5, 6, 7, 8})
        self.assertGreater(dropped[("train", "trou")], 0)

    def test_test_split_is_excluded_and_refused(self):
        data = (items("v", "c0", 0, 8, "train")
                + items("t", "c0", 0, 8, "test"))
        _, out, _ = self.prepare(data, 2)
        self.assertEqual({r["split"] for r in out}, {"train"})

        with self.assertRaises(ValueError):
            pf.check_splits(["train", "test"])

    def test_invalid_horizon_and_unknown_label(self):
        write_csv(self.src, items("v", "c0", 0, 8, "train"))
        rows, _ = pf.read_source(self.src, {"train"})
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                pf.generate_future_rows(rows, bad)

        rows[0]["label"] = "AMBIGU"
        with self.assertRaises(ValueError):
            pf.generate_future_rows(rows, 2)

    def test_verifier_detects_tampering(self):
        rows, out, _ = self.prepare(items("v", "c0", 0, 12, "train"), 2)

        wrong_label = [dict(r) for r in out]
        wrong_label[0]["label"] = "RIGHT" if out[0]["label"] != "RIGHT" else "LEFT"
        with self.assertRaises(ValueError):
            pf.verify_future_rows(wrong_label, rows, 2)

        leak = [dict(r) for r in out]
        leak[0]["image_path"] = leak[0]["target_image_path"]
        with self.assertRaises(ValueError):
            pf.verify_future_rows(leak, rows, 2)

    def run_main(self, **kwargs):
        args = argparse.Namespace(
            csv=str(self.src), horizon_frames=2,
            out=str(self.dir / "future.csv"),
            splits=["train", "val"], overwrite=False,
        )
        for k, v in kwargs.items():
            setattr(args, k, v)
        with contextlib.redirect_stdout(io.StringIO()):
            pf.main(args)

    def test_source_is_never_modified_and_output_not_overwritten(self):
        write_csv(self.src, items("v", "c0", 0, 12, "train"))
        before = sha(self.src)

        self.run_main()
        self.assertEqual(sha(self.src), before)
        self.assertTrue((self.dir / "future.stats.json").exists())

        with open(self.dir / "future.csv", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        self.assertEqual(header, [
            "image_path", "label", "split", "video_id", "piste",
            "current_label", "frame_index", "target_frame_index",
            "target_image_path", "horizon_frames",
        ])

        with self.assertRaises(FileExistsError):
            self.run_main()
        with self.assertRaises(ValueError):
            self.run_main(out=str(self.src), overwrite=True)
        self.assertEqual(sha(self.src), before)

    def test_stats_change_rate(self):
        rows, out, dropped = self.prepare(items("v", "c0", 0, 12, "train"), 2)
        stats = pf.compute_stats(rows, out, dropped, 2)["splits"]["train"]
        changed = sum(
            1 for i in range(10) if label_of(i) != label_of(i + 2)
        )
        self.assertEqual(stats["kept"], 10)
        self.assertEqual(stats["changed"], changed)
        self.assertEqual(stats["dropped_end_of_track"], 2)
        self.assertEqual(
            sum(map(sum, stats["transition_matrix_current_to_future"])), 10
        )


class PersistenceTests(unittest.TestCase):

    def test_persistence_equals_one_minus_change_rate(self):
        rows = [
            {"label": "LEFT", "current_label": "LEFT"},
            {"label": "STRAIGHT", "current_label": "LEFT"},
            {"label": "RIGHT", "current_label": "RIGHT"},
            {"label": "STRAIGHT", "current_label": "STRAIGHT"},
        ]
        s = persistence_baseline(rows)
        self.assertAlmostEqual(s["accuracy"], 0.75)
        self.assertEqual(s["n"], 4)
        self.assertEqual(s["confusion_matrix"],
                         [[1, 0, 0], [1, 1, 0], [0, 0, 1]])


@unittest.skipUnless(REAL_CSV.exists(), "CSV temporel absent")
class RealDataTests(unittest.TestCase):
    """Invariants sur les vraies données (train/val ; aucune image lue)."""

    def test_invariants_for_both_horizons(self):
        rows, _ = pf.read_source(REAL_CSV, {"train", "val"})
        self.assertEqual({r["split"] for r in rows}, {"train", "val"})
        n_groups = len({(r["split"], r["video_id"], r["piste"]) for r in rows})

        for horizon in (2, 5):
            out, _ = pf.generate_future_rows(rows, horizon)
            pf.verify_future_rows(out, rows, horizon)
            self.assertLessEqual(len(out), len(rows) - horizon * n_groups)
            self.assertGreater(len(out), 0)


if __name__ == "__main__":
    unittest.main()
