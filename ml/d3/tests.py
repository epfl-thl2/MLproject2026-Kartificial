"""Fast D3 regression tests requiring no dataset, GPU or downloads."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from .evaluate import metrics
from .labels import main as p1_labels
from .model import D3, combine, spatial_pool
from .preprocess import preprocess_crop
from .train import soft3


class ReleaseTests(unittest.TestCase):
    def test_mirror_and_uniform_probability_mean(self):
        logits = torch.tensor([[[5., 3., 1.]], [[0., 1., 5.]]])
        mirror = torch.tensor([[[1., 3., 5.]], [[5., 1., 0.]]])
        torch.testing.assert_close(combine(logits, mirror), logits.softmax(-1).mean(0))

    def test_spatial_pool_has_six_regions_and_ignores_cls(self):
        out = spatial_pool(torch.ones(2, 257, 384))
        self.assertEqual(tuple(out.shape), (2, 2304))
        without_cls = torch.ones(2, 257, 384)
        without_cls[:, 0] = 900
        torch.testing.assert_close(spatial_pool(without_cls), out)

    def test_soft3_boundaries(self):
        angles = torch.tensor([-18., -15., 0., 15., 18.])
        labels = torch.tensor([0, 1, 1, 1, 2])
        expected = [[1, 0, 0], [.5, .5, 0], [0, 1, 0], [0, .5, .5], [0, 0, 1]]
        torch.testing.assert_close(soft3(labels, angles), torch.tensor(expected))

    def test_mask_changes_image_by_source_without_mutation(self):
        crop = Image.new("RGB", (448, 314), "white")
        before = crop.tobytes()
        ghost = preprocess_crop(crop, source="ghosts")
        nml = preprocess_crop(crop, source="nml")
        self.assertEqual(ghost.shape, (3, 224, 224))
        self.assertFalse(torch.equal(ghost, nml))
        self.assertEqual(crop.tobytes(), before)

    def test_stream_uses_first_frame_in_each_tick(self):
        class Mock:
            def predict(self, image, **kwargs):
                return {"label": image}
        frames = [(0., "A"), (.1, "B"), (.2, "C"), (.39, "D"), (1.05, "E")]
        actual = list(D3.stream(Mock(), frames, source="ghosts"))
        self.assertEqual([item["label"] for item in actual], ["A", "C", "E"])

    def test_confusion_error_buckets(self):
        result = metrics(["LEFT", "STRAIGHT", "RIGHT"], ["RIGHT", "LEFT", "STRAIGHT"])
        self.assertEqual(result["correct"], 0)
        self.assertEqual(tuple(result[key] for key in ("false_turns", "missed_turns", "opposite_turns")), (1, 1, 1))

    def test_p1_reports_unusable_tracks(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "minimap_track.csv").write_text("frame,segment,x,y,score\nframe_1.jpg,0,42,42,0.6\n", encoding="utf-8")
            with patch("sys.argv", ["labels", folder]), redirect_stdout(StringIO()):
                p1_labels()
            self.assertIn(",NA", (path / "minimap_labels.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
