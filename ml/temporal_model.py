"""Modèle temporel `TemporalResNet18` (utilisé pour E6 et E7).

Architecture : un SEUL backbone ResNet18 partagé traite chaque frame de la
fenêtre indépendamment ; les T vecteurs de 512 caractéristiques sont
concaténés dans l'ordre chronologique (T x 512 = 1 536 pour T=3) puis passent
dans un petit MLP (Linear -> ReLU -> Dropout -> Linear) qui prédit les 3
classes. Aucun pooling temporel : l'ordre des frames est conservé.

Ce n'est pas un estimateur de flux optique : le réseau apprend implicitement
les relations entre les embeddings. Paramètres : 11 570 755 (+3,5 % vs le
ResNet18 statique), mais ~3x plus de calcul car trois images traversent le
backbone par exemple.
"""
import torch
import torch.nn as nn
from torchvision import models


class TemporalResNet18(nn.Module):
    """ResNet18 partagé + fusion par concaténation + MLP.

    Args:
        sequence_length: nombre de frames T attendu en entrée.
        pretrained: charger les poids ImageNet du backbone.
        hidden_dim: taille de la couche cachée du MLP.
        dropout: probabilité de dropout dans le MLP (actif en train).
    """

    def __init__(
        self,
        sequence_length=3,
        pretrained=True,
        hidden_dim=256,
        dropout=0.3,
    ):
        super().__init__()

        self.sequence_length = sequence_length

        # 1. Charger ResNet18
        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        self.backbone = models.resnet18(weights=weights)

        # 2. Supprimer la couche de classification : le backbone renvoie
        # alors directement les 512 caractéristiques après pooling.
        self.feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # 3. Créer le classifieur temporel
        self.classifier = nn.Sequential(
            nn.Linear(
                sequence_length * self.feature_dim,
                hidden_dim,
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x):
        """x : [B, T, C, H, W] -> logits [B, 3]."""

        # x : [B, T, C, H, W]
        batch_size, time_steps, channels, height, width = x.shape

        if time_steps != self.sequence_length:
            raise ValueError(
                f"Expected {self.sequence_length} frames, "
                f"got {time_steps}"
            )

        # 4. Regrouper les frames dans un seul batch : ResNet18 attend des
        # tenseurs 4D, donc [B*T, C, H, W] (backbone appliqué à chaque frame
        # avec les mêmes poids).
        x = x.reshape(
            batch_size * time_steps,
            channels,
            height,
            width,
        )

        # 5. Extraire les features de chaque frame
        features = self.backbone(x)

        # 6. Concaténer les features temporelles dans l'ordre chronologique
        features = features.reshape(
            batch_size,
            time_steps * self.feature_dim,
        )

        # 7. Prédire la direction (logits bruts : pas de softmax ici,
        # CrossEntropyLoss l'applique en interne)
        logits = self.classifier(features)

        return logits
