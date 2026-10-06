"""Tiny random model for pipeline tests only; never a pretrained baseline."""

import torch
from torch import nn

from .backbone import Backbone, Preprocessing


class DummyBackbone(Backbone):
    def __init__(self, feature_dim: int = 17):
        super().__init__()
        self.feature_dim = feature_dim
        self.preprocessing = Preprocessing()
        self.encoder = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                     nn.Linear(3, feature_dim), nn.ReLU())

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)


def create_backbone(feature_dim: int = 17):
    return DummyBackbone(feature_dim)
