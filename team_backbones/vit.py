"""Torchvision ViT-B/16 features for the shared animal classifier."""

import torch
from torch import nn
from torchvision.models import ViT_B_16_Weights, vit_b_16

from animal_training.backbone import Backbone, Preprocessing


class ViTBackbone(Backbone):
    def __init__(self, pretrained: bool = True, weights: str = "IMAGENET1K_V1"):
        super().__init__()
        if type(pretrained) is not bool:
            raise ValueError("pretrained must be a boolean")
        if not isinstance(weights, str) or weights not in ViT_B_16_Weights.__members__:
            raise ValueError(f"Unknown ViT-B/16 weights: {weights!r}")
        selected_weights = ViT_B_16_Weights[weights]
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
        self.encoder = vit_b_16(weights=selected_weights if pretrained else None,
                                image_size=crop_size[0])
        self.feature_dim = self.encoder.hidden_dim
        # Torchvision already selects the CLS token before this final head.
        # Remove its ImageNet classifier; AnimalClassifier supplies Linear(768, 8).
        self.encoder.heads = nn.Identity()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if tuple(images.shape[-2:]) != self.preprocessing.input_size:
            raise ValueError(f"These ViT weights require input size {self.preprocessing.input_size}; "
                             "use their native size rather than overriding --input-size")
        return self.encoder(images)


def create_backbone(pretrained: bool = True, weights: str = "IMAGENET1K_V1"):
    return ViTBackbone(pretrained=pretrained, weights=weights)
