"""Classification head and architecture-independent fine-tuning policy."""

import torch
from torch import nn

from .backbone import validate_backbone


class AnimalClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int = 8,
                 tuning: str = "classifier", trainable_modules=()):
        super().__init__()
        validate_backbone(backbone)
        self.backbone = backbone
        self.classifier = nn.Linear(backbone.feature_dim, num_classes)
        self.tuning = tuning
        self.trainable_modules = tuple(trainable_modules)
        if tuning not in {"classifier", "partial", "full"}:
            raise ValueError("Unknown tuning policy")
        if tuning != "partial" and self.trainable_modules:
            raise ValueError("Module selection is only supported for partial tuning")
        backbone.requires_grad_(tuning == "full")
        if tuning == "partial":
            if not self.trainable_modules or any(not name for name in self.trainable_modules):
                raise ValueError("Specify nonempty backbone module paths for partial tuning")
            for name in self.trainable_modules:
                module = backbone.get_submodule(name)
                if not any(True for _ in module.parameters()):
                    raise ValueError(f"Selected module {name!r} has no parameters")
                module.requires_grad_(True)
        self.train()

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen BatchNorm buffers and dropout must stay in evaluation mode.
        if mode and self.tuning != "full":
            self.backbone.eval()
            if self.tuning == "partial":
                for name in self.trainable_modules:
                    self.backbone.get_submodule(name).train()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3 or images.dtype != torch.float32:
            raise ValueError("Backbone input must be float32 [B, 3, H, W]")
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.tuning != "classifier"):
            features = self.backbone(images)
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            raise ValueError("Backbone must pool tokens/spatial maps and return [B, D]")
        if features.shape != (images.shape[0], self.backbone.feature_dim):
            raise ValueError("Backbone output shape does not match batch size / feature_dim")
        if features.dtype != torch.float32:
            raise ValueError("This float32 pipeline requires float32 backbone features")
        return self.classifier(features)  # raw logits; no softmax
