"""Tests du fine-tuning partiel (--trainable-layers last-block, E8).

Lancer depuis la racine :
    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -t . -v
"""
import argparse
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.train import (
    count_trainable_parameters,
    create_model,
    make_optimizer,
    run_epoch,
    set_frozen_batchnorm_eval,
    set_trainable_layers,
    validate_args,
)

EXPECTED_TRAINABLE = 8_395_267   # layer4 (8 393 728) + fc (1 539)
EXPECTED_TOTAL = 11_178_051

FROZEN_PREFIXES = ("conv1.", "bn1.", "layer1.", "layer2.", "layer3.")
TRAINABLE_PREFIXES = ("layer4.", "fc.")


def fresh_model(strategy):
    torch.manual_seed(0)
    model = create_model(pretrained=False)
    set_trainable_layers(model, strategy)
    return model


def tiny_loader():
    # 16 images 64x64 ; batch de 8 -> 2 itérations, BN layer4 valide.
    g = torch.Generator().manual_seed(1)
    x = torch.randn(16, 3, 64, 64, generator=g)
    y = torch.randint(0, 3, (16,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


def train_one_epoch(model):
    optimizer = make_optimizer(model, lr=1e-3)
    run_epoch(
        model, tiny_loader(), nn.CrossEntropyLoss(),
        torch.device("cpu"), optimizer,
    )


def batchnorms(model, prefixes):
    return [
        m for name, m in model.named_modules()
        if isinstance(m, nn.BatchNorm2d) and name.startswith(prefixes)
    ]


class FreezeTests(unittest.TestCase):

    def test_only_layer4_and_fc_are_trainable(self):
        model = fresh_model("last-block")
        for name, p in model.named_parameters():
            if name.startswith(FROZEN_PREFIXES):
                self.assertFalse(p.requires_grad, name)
            else:
                self.assertTrue(name.startswith(TRAINABLE_PREFIXES), name)
                self.assertTrue(p.requires_grad, name)

    def test_trainable_parameter_count(self):
        model = fresh_model("last-block")
        self.assertEqual(count_trainable_parameters(model), EXPECTED_TRAINABLE)
        self.assertEqual(
            sum(p.numel() for p in model.parameters()), EXPECTED_TOTAL
        )

    def test_all_is_default_behaviour(self):
        model = fresh_model("all")
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertEqual(count_trainable_parameters(model), EXPECTED_TOTAL)

    def test_optimizer_receives_only_trainable_parameters(self):
        model = fresh_model("last-block")
        optimizer = make_optimizer(model, lr=1e-4)
        in_optimizer = {
            id(p) for g in optimizer.param_groups for p in g["params"]
        }
        trainable = {id(p) for p in model.parameters() if p.requires_grad}
        self.assertEqual(in_optimizer, trainable)

    def test_unknown_strategy_rejected(self):
        with self.assertRaises(ValueError):
            set_trainable_layers(create_model(pretrained=False), "layer3")


class BatchNormTests(unittest.TestCase):

    def test_eval_only_for_frozen_batchnorm(self):
        model = fresh_model("last-block")
        model.train()
        set_frozen_batchnorm_eval(model)

        frozen = batchnorms(model, FROZEN_PREFIXES)
        trainable = batchnorms(model, TRAINABLE_PREFIXES)
        self.assertTrue(frozen and trainable)
        self.assertTrue(all(not m.training for m in frozen))
        self.assertTrue(all(m.training for m in trainable))

    def test_run_epoch_keeps_layer4_bn_in_train_mode(self):
        # Régression : l'ancienne logique mettait TOUTES les BN en eval
        # dès qu'un paramètre était gelé.
        model = fresh_model("last-block")
        train_one_epoch(model)
        self.assertTrue(
            all(m.training for m in batchnorms(model, TRAINABLE_PREFIXES))
        )
        self.assertTrue(
            all(not m.training for m in batchnorms(model, FROZEN_PREFIXES))
        )

    def test_default_all_leaves_every_bn_in_train_mode(self):
        model = fresh_model("all")
        train_one_epoch(model)
        self.assertTrue(all(m.training for m in batchnorms(model, ("",))))

    def test_fully_frozen_backbone_keeps_every_bn_in_eval(self):
        # Comportement de --freeze-epochs (E3), phase 1 : fc seule.
        model = fresh_model("all")
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
        train_one_epoch(model)
        self.assertTrue(all(not m.training for m in batchnorms(model, ("",))))


class GradientAndUpdateTests(unittest.TestCase):

    def test_gradients_and_updates_after_one_epoch(self):
        model = fresh_model("last-block")
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        bn_before = {
            n: (b.detach().clone())
            for n, b in model.named_buffers()
        }

        optimizer = make_optimizer(model, lr=1e-3)
        run_epoch(
            model, tiny_loader(), nn.CrossEntropyLoss(),
            torch.device("cpu"), optimizer,
        )

        for name, p in model.named_parameters():
            if name.startswith(FROZEN_PREFIXES):
                self.assertIsNone(p.grad, name)
                self.assertTrue(torch.equal(p, before[name]), name)
            else:
                self.assertIsNotNone(p.grad, name)

        # Au moins un poids de layer4 et de fc a bougé
        for prefix in TRAINABLE_PREFIXES:
            self.assertTrue(any(
                not torch.equal(p, before[n])
                for n, p in model.named_parameters() if n.startswith(prefix)
            ), prefix)

        # Statistiques BN : inchangées pour les couches gelées,
        # mises à jour pour layer4.
        for name, buf in model.named_buffers():
            same = torch.equal(buf, bn_before[name])
            if name.startswith(FROZEN_PREFIXES):
                self.assertTrue(same, name)
            elif name.startswith("layer4.") and "num_batches_tracked" in name:
                self.assertFalse(same, name)
            elif name.startswith("layer4.") and "running_mean" in name:
                self.assertFalse(same, name)


class ArgumentValidationTests(unittest.TestCase):

    def args(self, **kwargs):
        base = dict(
            freeze_epochs=0, trainable_layers="all", architecture="resnet18"
        )
        base.update(kwargs)
        return argparse.Namespace(**base)

    def test_last_block_with_freeze_epochs_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_args(
                self.args(trainable_layers="last-block", freeze_epochs=2)
            )

    def test_valid_combinations(self):
        validate_args(self.args())
        validate_args(self.args(freeze_epochs=2))
        validate_args(self.args(trainable_layers="last-block"))

    def test_negative_freeze_epochs_rejected(self):
        with self.assertRaises(ValueError):
            validate_args(self.args(freeze_epochs=-1))


if __name__ == "__main__":
    unittest.main()
