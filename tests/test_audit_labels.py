"""Tests de ml.audit_labels (sélection, contexte, rendu)."""
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from ml import audit_labels as au
from tests.test_sequence_dataset import write_csv

CYCLE = ["LEFT", "STRAIGHT", "RIGHT", "STRAIGHT"]


def make_items():
    items = []
    for piste, start in (("c0", 0), ("c1", 100), ("c2", 200)):
        for i in range(start, start + 24):
            items.append(("v", piste, i, CYCLE[i % 4], "val"))
    items += [("t", "c0", i, "LEFT", "test") for i in range(300, 310)]
    return items


class AuditTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.csv = self.dir / "src.csv"
        write_csv(self.csv, make_items())

    def groups(self):
        return au.load_groups(self.csv, "val")

    def test_test_split_refused(self):
        with self.assertRaises(ValueError):
            au.load_groups(self.csv, "test")
        with self.assertRaises(ValueError):
            au.check_split("test")

    def test_random_is_deterministic_stratified_and_spread(self):
        g = self.groups()
        a = au.select_random(g, 6, seed=1)
        b = au.select_random(g, 6, seed=1)
        self.assertEqual(a, b)
        for label in au.CLASSES:
            chosen = [c for c in a if c["label"] == label]
            self.assertEqual(len(chosen), 6)
            # tourniquet : les 3 circuits sont représentés
            self.assertEqual(len({c["key"][1] for c in chosen}), 3)
            for c in chosen:
                self.assertEqual(g[c["key"]][c["index"]]["label"], label)

    def test_random_never_picks_test_frames(self):
        for c in au.select_random(self.groups(), 10):
            self.assertNotEqual(c["key"][0], "t")

    def test_errors_ranked_by_confidence_per_class(self):
        cands = [
            {"key": ("v", "c0"), "index": 1, "label": "LEFT",
             "pred": "STRAIGHT", "p_pred": 0.6},
            {"key": ("v", "c0"), "index": 2, "label": "LEFT",
             "pred": "RIGHT", "p_pred": 0.99},
            {"key": ("v", "c0"), "index": 3, "label": "LEFT",
             "pred": "LEFT", "p_pred": 0.999},     # correct : exclu
            {"key": ("v", "c0"), "index": 4, "label": "RIGHT",
             "pred": "LEFT", "p_pred": 0.8},
        ]
        out = au.select_errors(cands, per_class=1)
        self.assertEqual([c["index"] for c in out], [2, 4])

    def test_context_never_leaves_circuit(self):
        g = self.groups()
        # c0 = frames 0..23 ; c1 démarre à 100 (pas de continuité)
        cells = au.context_cells(g, ("v", "c0"), 21, 26)
        present = [i for i, r in cells if r is not None]
        self.assertEqual(present, [21, 22, 23])
        for i, row in cells:
            if row is not None:
                self.assertEqual(row["piste"], "c0")

    def test_range_validation(self):
        g = self.groups()
        self.assertEqual(au.select_range(g, "v", 5, 8), ("v", "c0"))
        with self.assertRaises(ValueError):
            au.select_range(g, "v", 20, 30)      # frames absentes
        with self.assertRaises(ValueError):
            au.select_range(g, "v", 8, 5)
        with self.assertRaises(ValueError):
            au.select_range(g, "v", 0, 20)       # trop longue

    def test_render_sheet_writes_png_with_missing_frames(self):
        root = self.dir / "root"
        (root / "images" / "v").mkdir(parents=True)
        g = self.groups()
        for i in range(0, 24):
            Image.new("RGB", (320, 180), (i * 10, 50, 50)).save(
                root / "images" / "v" / f"v_{i:05d}.jpg"
            )
        cells = au.context_cells(g, ("v", "c0"), 21, 26)
        out = self.dir / "sheet.png"
        au.render_sheet(out, "titre", cells, root, highlight=22,
                        extras={22: "modèle: LEFT (0.90)"})
        with Image.open(out) as img:
            self.assertGreater(img.width, 6 * 240)
            self.assertGreater(img.height, 135)


if __name__ == "__main__":
    unittest.main()
