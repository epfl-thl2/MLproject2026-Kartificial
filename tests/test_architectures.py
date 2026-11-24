"""Tests du choix d'architecture (resnet18 par défaut, efficientnet_b0).

Aucun téléchargement : les poids ImageNet ne sont jamais chargés ici.
"""
import argparse
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

from ml.train import (
    ARCHITECTURES,
    count_trainable_parameters,
    create_model,
    create_model_from_checkpoint,
    make_optimizer,
    run_epoch,
    validate_args,
)

RESNET_PARAMS = 11_178_051
EFFNET_PARAMS = 4_011_391          # 5 288 548 - tête 1000 cl. + tête 3 cl.
E0_CHECKPOINT = Path("runs/full_v1_baseline/best_model.pt")


def tiny_loader():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(16, 3, 64, 64, generator=g)
    y = torch.randint(0, 3, (16,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


class CreateModelTests(unittest.TestCase):

    def test_default_architecture_is_unchanged_resnet18(self):
        model = create_model(pretrained=False)
        self.assertTrue(hasattr(model, "layer4"))
        self.assertEqual(model.fc.out_features, 3)
        self.assertEqual(sum(p.numel() for p in model.parameters()),
                         RESNET_PARAMS)

    def test_efficientnet_head_has_three_classes_and_keeps_dropout(self):
        model = create_model(pretrained=False, architecture="efficientnet_b0")
        self.assertIsInstance(model.classifier[0], nn.Dropout)
        self.assertEqual(model.classifier[0].p, 0.2)
        self.assertEqual(model.classifier[1].in_features, 1280)
        self.assertEqual(model.classifier[1].out_features, 3)
        self.assertEqual(sum(p.numel() for p in model.parameters()),
                         EFFNET_PARAMS)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_output_shape(self):
        for arch in ARCHITECTURES:
            model = create_model(pretrained=False, architecture=arch).eval()
            out = model(torch.zeros(2, 3, 224, 224))
            self.assertEqual(tuple(out.shape), (2, 3), arch)

    def test_unknown_architecture_rejected(self):
        with self.assertRaises(ValueError):
            create_model(pretrained=False, architecture="vgg16")

    def test_imagenet_weights_are_requested_for_efficientnet(self):
        real = models.efficientnet_b0
        seen = {}

        def fake(weights=None):
            seen["weights"] = weights
            return real(weights=None)           # pas de téléchargement

        with mock.patch.object(models, "efficientnet_b0", fake):
            create_model(pretrained=True, architecture="efficientnet_b0")
            self.assertEqual(
                seen["weights"], models.EfficientNet_B0_Weights.DEFAULT
            )
            create_model(pretrained=False, architecture="efficientnet_b0")
            self.assertIsNone(seen["weights"])


class CheckpointLoadingTests(unittest.TestCase):

    def checkpoint(self, arch, with_key=True):
        model = create_model(pretrained=False, architecture=arch)
        ckpt = {"model_state": model.state_dict()}
        if with_key:
            ckpt["architecture"] = arch
        return ckpt, model

    def test_roundtrip_both_architectures(self):
        for arch in ARCHITECTURES:
            ckpt, model = self.checkpoint(arch)
            loaded = create_model_from_checkpoint(ckpt)
            for (n1, p1), (n2, p2) in zip(model.state_dict().items(),
                                          loaded.state_dict().items()):
                self.assertEqual(n1, n2)
                self.assertTrue(torch.equal(p1, p2), n1)

    def test_legacy_checkpoint_without_key_is_resnet18(self):
        ckpt, _ = self.checkpoint("resnet18", with_key=False)
        self.assertNotIn("architecture", ckpt)
        self.assertTrue(hasattr(create_model_from_checkpoint(ckpt), "layer4"))

    def test_temporal_or_unknown_architecture_rejected(self):
        ckpt, _ = self.checkpoint("resnet18")
        for arch in ("temporal_resnet18", "vgg16"):
            ckpt["architecture"] = arch
            with self.assertRaises(ValueError):
                create_model_from_checkpoint(ckpt)

    def test_mismatched_weights_fail_loudly(self):
        ckpt, _ = self.checkpoint("resnet18")
        ckpt["architecture"] = "efficientnet_b0"
        with self.assertRaises(RuntimeError):
            create_model_from_checkpoint(ckpt)

    @unittest.skipUnless(E0_CHECKPOINT.exists(), "checkpoint E0 absent")
    def test_real_e0_checkpoint_still_loads(self):
        ckpt = torch.load(E0_CHECKPOINT, map_location="cpu",
                          weights_only=True)
        self.assertNotIn("architecture", ckpt)     # ancien format
        model = create_model_from_checkpoint(ckpt)
        self.assertEqual(sum(p.numel() for p in model.parameters()),
                         RESNET_PARAMS)


class ArgumentCompatibilityTests(unittest.TestCase):

    def args(self, **kwargs):
        base = dict(freeze_epochs=0, trainable_layers="all",
                    architecture="resnet18")
        base.update(kwargs)
        return argparse.Namespace(**base)

    def test_efficientnet_defaults_are_valid(self):
        validate_args(self.args(architecture="efficientnet_b0"))

    def test_resnet_only_options_rejected_for_efficientnet(self):
        with self.assertRaises(ValueError):
            validate_args(self.args(architecture="efficientnet_b0",
                                    freeze_epochs=2))
        with self.assertRaises(ValueError):
            validate_args(self.args(architecture="efficientnet_b0",
                                    trainable_layers="last-block"))

    def test_resnet_options_still_valid(self):
        validate_args(self.args(freeze_epochs=2))
        validate_args(self.args(trainable_layers="last-block"))


class TrainingLoopTests(unittest.TestCase):

    def test_run_epoch_trains_efficientnet(self):
        torch.manual_seed(0)
        model = create_model(pretrained=False, architecture="efficientnet_b0")
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        self.assertEqual(count_trainable_parameters(model), EFFNET_PARAMS)

        optimizer = make_optimizer(model, lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        cpu = torch.device("cpu")

        train = run_epoch(model, tiny_loader(), criterion, cpu, optimizer)
        # Rien n'est gelé : toutes les BatchNorm restent en mode train
        self.assertTrue(all(m.training for m in model.modules()
                            if isinstance(m, nn.BatchNorm2d)))
        self.assertTrue(model.classifier[0].training)   # dropout actif
        self.assertTrue(any(not torch.equal(p, before[n])
                            for n, p in model.named_parameters()))

        val = run_epoch(model, tiny_loader(), criterion, cpu)
        self.assertFalse(model.classifier[0].training)  # dropout coupé
        for metrics in (train, val):
            self.assertEqual(set(metrics), {"loss", "accuracy", "macro_f1"})


if __name__ == "__main__":
    unittest.main()
