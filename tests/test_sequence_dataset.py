"""Tests de MarioKartSequenceDataset (continuité, ordre, stride).

Lancer depuis la racine :
    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -t . -v
"""
import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from ml.sequence_dataset import MarioKartSequenceDataset

REAL_CSV = Path("data/subsets/full_v1_temporal.csv")


def write_csv(path, items):
    """items : (video_id, piste, frame_index, label, split)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["image_path", "label", "split", "video_id", "piste"]
        )
        for video, piste, idx, label, split in items:
            writer.writerow([
                f"images/{video}/{video}_{idx:05d}.jpg",
                label, split, video, piste,
            ])


def build(csv_path, **kwargs):
    # Le constructeur affiche des statistiques : on les masque.
    with contextlib.redirect_stdout(io.StringIO()):
        return MarioKartSequenceDataset(csv_path, ".", **kwargs)


def frame_ids(dataset):
    return [
        [MarioKartSequenceDataset.frame_index(r["image_path"])
         for r in sequence]
        for sequence in dataset.samples
    ]


class SyntheticSequenceTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.csv = Path(self.tmp.name) / "seq.csv"

    def make(self, items, **kwargs):
        write_csv(self.csv, items)
        return build(self.csv, split="train", **kwargs)

    def test_stride1_windows_are_consecutive(self):
        items = [("v", "c0", i, "STRAIGHT", "train") for i in range(6)]
        ds = self.make(items, frame_stride=1)
        self.assertEqual(
            frame_ids(ds),
            [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]],
        )

    def test_stride2_windows_are_spaced_by_two(self):
        items = [("v", "c0", i, "STRAIGHT", "train") for i in range(7)]
        ds = self.make(items, frame_stride=2)
        self.assertEqual(
            frame_ids(ds), [[0, 2, 4], [1, 3, 5], [2, 4, 6]]
        )

    def test_target_is_last_frame_and_never_future(self):
        items = [
            ("v", "c0", i, "LEFT" if i == 4 else "STRAIGHT", "train")
            for i in range(7)
        ]
        ds = self.make(items, frame_stride=2)
        for sequence, row in zip(ds.samples, ds.rows):
            self.assertIs(row, sequence[-1])
            ids = frame_ids(ds)[ds.rows.index(row)]
            self.assertEqual(ids, sorted(ids))

    def test_gap_on_skipped_frame_excludes_window(self):
        # Frame 3 manquante : le stride 2 ne doit pas "sauter" le trou.
        items = [
            ("v", "c0", i, "STRAIGHT", "train")
            for i in range(12) if i != 3
        ]
        ds = self.make(items, frame_stride=2)
        # Fenêtres valides = 5 frames contiguës [i-4..i] sans la frame 3,
        # donc cibles 8..11 uniquement (4..7 est trop court / contient 3
        # pour les cibles 4..6 : [0..4],[1..5],[2..6] traversent le trou).
        self.assertEqual(
            frame_ids(ds),
            [[4, 6, 8], [5, 7, 9], [6, 8, 10], [7, 9, 11]],
        )

    def test_windows_never_cross_pistes_or_videos(self):
        items = (
            [("v", "c0", i, "STRAIGHT", "train") for i in range(5)]
            + [("v", "c1", i, "STRAIGHT", "train") for i in range(5, 10)]
            + [("w", "c0", i, "STRAIGHT", "train") for i in range(10, 15)]
        )
        ds = self.make(items, frame_stride=1)
        for sequence in ds.samples:
            self.assertEqual(
                len({(r["video_id"], r["piste"]) for r in sequence}), 1
            )
        # 3 groupes de 5 frames -> 3 fenêtres chacun
        self.assertEqual(len(ds), 9)

    def test_split_filter(self):
        items = (
            [("v", "c0", i, "STRAIGHT", "train") for i in range(5)]
            + [("w", "c0", i, "STRAIGHT", "val") for i in range(5)]
        )
        ds = self.make(items)
        self.assertTrue(all(r["split"] == "train" for r in ds.rows))

    def test_invalid_stride_or_length(self):
        items = [("v", "c0", i, "STRAIGHT", "train") for i in range(6)]
        write_csv(self.csv, items)
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                build(self.csv, split="train", frame_stride=bad)
        with self.assertRaises(ValueError):
            build(self.csv, split="train", sequence_length=0)

    def test_duplicate_frame_rejected(self):
        items = [("v", "c0", i, "STRAIGHT", "train") for i in range(5)]
        items.append(("v", "c0", 2, "STRAIGHT", "train"))
        write_csv(self.csv, items)
        with self.assertRaises(ValueError):
            build(self.csv, split="train")

    def test_getitem_shape_order_and_label(self):
        # Images de couleur unie différente par frame : vérifie l'ordre.
        root = Path(self.tmp.name)
        items = []
        for i in range(5):
            rel = root / "images" / "v"
            rel.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), (i * 40, 0, 0)).save(
                rel / f"v_{i:05d}.jpg", quality=100
            )
            items.append(("v", "c0", i, "RIGHT" if i == 4 else "LEFT", "train"))
        write_csv(self.csv, items)
        with contextlib.redirect_stdout(io.StringIO()):
            ds = MarioKartSequenceDataset(
                self.csv, root, split="train", frame_stride=2
            )
        images, label = ds[0]  # frames 0, 2, 4
        self.assertEqual(tuple(images.shape), (3, 3, 224, 224))
        self.assertEqual(label, 2)  # RIGHT = label de la frame 4
        reds = [images[t, 0].mean().item() for t in range(3)]
        self.assertLess(reds[0], reds[1])
        self.assertLess(reds[1], reds[2])


@unittest.skipUnless(REAL_CSV.exists(), "CSV temporel absent")
class RealDatasetCountTests(unittest.TestCase):
    """Effectifs attendus (handoff §9.3 et §12.2, vérifiés sur le CSV)."""

    EXPECTED = {
        1: {"train": 8519, "val": 3281, "test": 3035},
        2: {"train": 8495, "val": 3273, "test": 3027},
    }

    def test_counts(self):
        # Compte uniquement : aucune image ouverte, aucune métrique.
        for stride, splits in self.EXPECTED.items():
            for split, expected in splits.items():
                ds = build(REAL_CSV, split=split, frame_stride=stride)
                self.assertEqual(len(ds), expected, (stride, split))

    def test_stride2_targets_subset_of_stride1(self):
        for split in ("train", "val"):
            s1 = {r["image_path"] for r in
                  build(REAL_CSV, split=split, frame_stride=1).rows}
            s2 = {r["image_path"] for r in
                  build(REAL_CSV, split=split, frame_stride=2).rows}
            self.assertTrue(s2 <= s1)


if __name__ == "__main__":
    unittest.main()
