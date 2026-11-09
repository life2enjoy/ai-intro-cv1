"""Torchvision ConvNeXt-Tiny features for the shared animal classifier."""

import torch
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from animal_training.backbone import Backbone, Preprocessing


class ConvNeXtBackbone(Backbone):
    def __init__(self, pretrained: bool = True, weights: str = "IMAGENET1K_V1"):
        super().__init__()
        if type(pretrained) is not bool:
            raise ValueError("pretrained must be a boolean")
        if not isinstance(weights, str) or weights not in ConvNeXt_Tiny_Weights.__members__:
            raise ValueError(f"Unknown ConvNeXt-Tiny weights: {weights!r}")
        selected_weights = ConvNeXt_Tiny_Weights[weights]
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
        self.encoder = convnext_tiny(weights=selected_weights if pretrained else None)
        # classifier = Sequential(LayerNorm2d(768), Flatten(1), Linear(768, 1000)); forward
        # already applies global average pooling before it. Keep the LayerNorm + Flatten and
        # drop only the ImageNet Linear, so the encoder returns [B, 768].
        # AnimalClassifier supplies Linear(768, 8).
        self.feature_dim = self.encoder.classifier[-1].in_features
        self.encoder.classifier[-1] = nn.Identity()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)


def create_backbone(pretrained: bool = True, weights: str = "IMAGENET1K_V1"):
    return ConvNeXtBackbone(pretrained=pretrained, weights=weights)
