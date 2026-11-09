import torch
from torch import nn
from torchvision.models import swin_t, Swin_T_Weights

from animal_training.backbone import Backbone, Preprocessing


class SwinTBackbone(Backbone):
    def __init__(
        self,
        pretrained: bool = True,
        weights: str = "IMAGENET1K_V1",
    ):
        super().__init__()

        if pretrained:
            if weights == "IMAGENET1K_V1":
                selected_weights = Swin_T_Weights.IMAGENET1K_V1
            elif weights == "DEFAULT":
                selected_weights = Swin_T_Weights.DEFAULT
            else:
                raise ValueError(
                    f"Unsupported Swin-T weights: {weights}"
                )
        else:
            selected_weights = None

        # Official torchvision Swin-T model
        model = swin_t(weights=selected_weights)

        # Swin-T produces 768-dimensional features before its classifier.
        self.feature_dim = model.head.in_features

        # Remove the original ImageNet 1000-class classifier.
        # The team's framework will attach its own Linear(768, 8) head.
        model.head = nn.Identity()

        self.encoder = model

        # Preprocessing for torchvision Swin-T ImageNet-1K weights
        self.preprocessing = Preprocessing(
            input_size=(224, 224),
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            resize_size=232,
            interpolation="bicubic",
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)


def create_backbone(
    pretrained: bool = True,
    weights: str = "IMAGENET1K_V1",
):
    return SwinTBackbone(
        pretrained=pretrained,
        weights=weights,
    )
