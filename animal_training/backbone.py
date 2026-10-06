"""The model integration contract; deliberately contains no pretrained models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import importlib
import math

import torch
from torch import nn


@dataclass(frozen=True)
class Preprocessing:
    input_size: tuple[int, int] = (224, 224)  # H, W
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    resize_size: int | tuple[int, int] | None = 256
    interpolation: str = "bilinear"

    def __post_init__(self):
        if len(self.input_size) != 2 or any(not isinstance(x, int) or x <= 0 for x in self.input_size):
            raise ValueError("preprocessing.input_size must be positive (H, W)")
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("RGB normalization needs three mean/std values")
        if not all(math.isfinite(x) for x in (*self.mean, *self.std)) or any(x <= 0 for x in self.std):
            raise ValueError("Normalization must be finite, with positive std")
        if self.interpolation not in {"bilinear", "bicubic", "nearest"}:
            raise ValueError("Unsupported interpolation")
        if self.resize_size is not None:
            sizes = (self.resize_size,) if isinstance(self.resize_size, int) else self.resize_size
            if len(sizes) not in {1, 2} or any(not isinstance(x, int) or x <= 0 for x in sizes):
                raise ValueError("resize_size must be a positive int or (H, W)")
            if len(sizes) == 1 and sizes[0] < max(self.input_size):
                raise ValueError("resize_size must cover the evaluation crop")
            if len(sizes) == 2 and any(a < b for a, b in zip(sizes, self.input_size)):
                raise ValueError("resize_size must cover the evaluation crop")


class Backbone(nn.Module, ABC):
    """Subclass or supply an nn.Module with the same metadata/forward contract."""

    feature_dim: int
    preprocessing: Preprocessing

    @abstractmethod
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """float32 [B, 3, H, W] -> floating features [B, feature_dim]."""
        raise NotImplementedError


def validate_backbone(backbone: nn.Module):
    if not isinstance(backbone, nn.Module):
        raise TypeError("Backbone factory must return an nn.Module")
    dim = getattr(backbone, "feature_dim", None)
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError("Backbone must expose a positive integer feature_dim")
    if not isinstance(getattr(backbone, "preprocessing", None), Preprocessing):
        raise TypeError("Backbone must expose preprocessing: Preprocessing")


def load_backbone(factory_path: str, **kwargs) -> nn.Module:
    """Load a teammate's module:function factory without editing the trainer."""
    module_name, separator, factory_name = factory_path.partition(":")
    if not separator or not module_name or not factory_name:
        raise ValueError("backbone must be 'python.module:create_backbone'")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name and not module_name.startswith(f"{exc.name}."):
            raise ImportError(f"Backbone module {module_name} requires missing dependency {exc.name}") from exc
        raise ImportError(
            f"Cannot import {module_name}. Add the team's backbone module and use "
            "--backbone module:create_backbone. For pipeline checks use "
            "--backbone animal_training.dummy:create_backbone --backbone-kwargs '{}'."
        ) from exc
    backbone = getattr(module, factory_name)(**kwargs)
    validate_backbone(backbone)
    return backbone
