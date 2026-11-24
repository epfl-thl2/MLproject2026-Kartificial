
import torch
import torch.nn as nn
from torchvision import models


class TemporalResNet18(nn.Module):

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

        # 2. Supprimer la couche de classification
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

        # x : [B, T, C, H, W]
        batch_size, time_steps, channels, height, width = x.shape

        if time_steps != self.sequence_length:
            raise ValueError(
                f"Expected {self.sequence_length} frames, "
                f"got {time_steps}"
            )

        # 4. Regrouper les frames dans un seul batch
        x = x.reshape(
            batch_size * time_steps,
            channels,
            height,
            width,
        )

        # 5. Extraire les features de chaque frame
        features = self.backbone(x)

        # 6. Concaténer les features temporelles
        features = features.reshape(
            batch_size,
            time_steps * self.feature_dim,
        )

        # 7. Prédire la direction
        logits = self.classifier(features)

        return logits
