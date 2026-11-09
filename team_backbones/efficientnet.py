"""Torchvision EfficientNet-B0 features for the shared animal classifier."""

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from animal_training.backbone import Backbone, Preprocessing


class EfficientNetBackbone(Backbone):
    def __init__(self, pretrained: bool = True, weights: str = "IMAGENET1K_V1"):
        super().__init__()
        if type(pretrained) is not bool:
            raise ValueError("pretrained must be a boolean")
        if not isinstance(weights, str) or weights not in EfficientNet_B0_Weights.__members__:
            raise ValueError(f"Unknown EfficientNet-B0 weights: {weights!r}")
        selected_weights = EfficientNet_B0_Weights[weights]
        transform = selected_weights.transforms()
        crop_size = tuple(transform.crop_size)
        if len(crop_size) == 1:
            crop_size = crop_size * 2
        resize_size = tuple(transform.resize_size)
        resize_size = resize_size[0] if len(resize_size) == 1 else resize_size
        self.preprocessing = Preprocessing(
            input_size=crop_size, resize_size=resize_size,
            mean=tuple(transform.mean), std=tuple(transform.std),
            interpolation=transform.interpolation.value,
        )
        self.encoder = efficientnet_b0(weights=selected_weights if pretrained else None)
        # classifier = Sequential(Dropout(0.2), Linear(1280, 1000)); forward already
        # applies global average pooling + flatten before it, so dropping it yields [B, 1280].
        # AnimalClassifier supplies Linear(1280, 8).
        self.feature_dim = self.encoder.classifier[-1].in_features
        self.encoder.classifier = nn.Identity()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)


def create_backbone(pretrained: bool = True, weights: str = "IMAGENET1K_V1"):
    return EfficientNetBackbone(pretrained=pretrained, weights=weights)
