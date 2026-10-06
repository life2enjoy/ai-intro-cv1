"""Small JSON configuration with defaults for the agreed baseline."""

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path


CLASSES = ("dog", "cat", "deer", "fox", "bear", "rabbit", "squirrel", "wolf")


@dataclass
class Config:
    data_root: str = "dataset"
    output_dir: str = "outputs"
    model_name: str | None = None
    experiment_id: str | None = None
    deterministic: bool = True
    max_misclassified_examples: int = 20
    inference_warmup_batches: int = 2
    classes: tuple[str, ...] = CLASSES
    num_classes: int = 8
    # Implemented by the model teammate; no architecture is implemented here.
    backbone: str = "team_backbones.resnet18:create_backbone"
    backbone_kwargs: dict = field(default_factory=lambda: {"pretrained": True})
    # None uses backbone.preprocessing.input_size (baseline: 224 x 224).
    input_size: tuple[int, int] | None = None
    tuning: str = "classifier"
    trainable_modules: tuple[str, ...] = ()
    loss: str = "CrossEntropyLoss"
    loss_kwargs: dict = field(default_factory=dict)
    optimizer: str = "Adam"
    optimizer_kwargs: dict = field(default_factory=dict)
    learning_rate: float = 1e-3
    batch_size: int = 32
    epochs: int = 10
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"
    imbalance: str = "none"
    selection_metric: str = "macro_f1"

    def __post_init__(self):
        import re
        for name in ("model_name", "experiment_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str)
                                      or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)):
                raise ValueError(f"{name} must be a plain identifier (letters, digits, _, -, .)")
        if type(self.deterministic) is not bool:
            raise ValueError("deterministic must be a boolean")
        for name in ("max_misclassified_examples", "inference_warmup_batches"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not isinstance(self.classes, (list, tuple)) or not self.classes:
            raise ValueError("classes must be a nonempty list of class names")
        if any(not isinstance(name, str) or not name or name.strip() != name for name in self.classes):
            raise ValueError("Class names must be nonempty strings without surrounding whitespace")
        self.classes = tuple(self.classes)
        if not isinstance(self.trainable_modules, (list, tuple)):
            raise ValueError("trainable_modules must be a list of submodule paths")
        self.trainable_modules = tuple(self.trainable_modules)
        if self.input_size is not None:
            if not isinstance(self.input_size, (list, tuple)):
                raise ValueError("input_size must contain positive integer [height, width]")
            self.input_size = tuple(self.input_size)
            if len(self.input_size) != 2 or any(type(x) is not int or x <= 0 for x in self.input_size):
                raise ValueError("input_size must contain positive integer [height, width]")
        for name in ("num_classes", "batch_size", "epochs", "seed", "num_workers"):
            value = getattr(self, name)
            minimum = 0 if name in {"seed", "num_workers"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.seed >= 2**32:
            raise ValueError("seed must be smaller than 2**32 for NumPy compatibility")
        if self.num_classes != len(self.classes) or len(set(self.classes)) != len(self.classes):
            raise ValueError("num_classes must match the unique class names")
        if (isinstance(self.learning_rate, bool) or not isinstance(self.learning_rate, (int, float))
                or not math.isfinite(self.learning_rate) or self.learning_rate <= 0):
            raise ValueError("learning_rate must be finite and positive")
        if self.tuning not in {"classifier", "partial", "full"}:
            raise ValueError("tuning must be classifier, partial or full")
        if self.tuning == "partial" and not self.trainable_modules:
            raise ValueError("partial tuning requires trainable_modules")
        if any(not isinstance(name, str) or not name for name in self.trainable_modules):
            raise ValueError("trainable_modules must contain nonempty submodule paths")
        if self.tuning != "partial" and self.trainable_modules:
            raise ValueError("trainable_modules is only used with partial tuning")
        if self.imbalance not in {"none", "loss", "sampler"}:
            raise ValueError("imbalance must be none, loss or sampler")
        if self.selection_metric not in {"accuracy", "macro_f1", "weighted_f1"}:
            raise ValueError("Unsupported validation selection_metric")
        if self.loss not in {"CrossEntropyLoss", "MultiMarginLoss"}:
            raise ValueError("loss must be CrossEntropyLoss or MultiMarginLoss (raw logits + class indices)")
        if self.optimizer not in {"Adam", "AdamW", "SGD"}:
            raise ValueError("optimizer must be Adam, AdamW or SGD")
        for name in ("backbone_kwargs", "loss_kwargs", "optimizer_kwargs"):
            if not isinstance(getattr(self, name), dict):
                raise ValueError(f"{name} must be a JSON object")
        if self.loss_kwargs.get("reduction", "mean") != "mean" or "weight" in self.loss_kwargs:
            raise ValueError("Loss must use mean reduction; class weights come from --imbalance loss")
        if {"size_average", "reduce"} & self.loss_kwargs.keys():
            raise ValueError("Deprecated loss reduction options are not supported; use reduction='mean'")
        if "lr" in self.optimizer_kwargs:
            raise ValueError("Set learning_rate rather than optimizer_kwargs.lr")
        if "params" in self.optimizer_kwargs:
            raise ValueError("Optimizer parameters are selected by the fine-tuning policy")

    @classmethod
    def from_json(cls, path: str | Path):
        with Path(path).open(encoding="utf-8") as handle:
            values = json.load(handle)
        # Saved effective configs include reporting metadata, not constructor arguments.
        for key in ("preprocessing", "transforms", "experiment_metadata"):
            values.pop(key, None)
        return cls(**values)

    def to_dict(self):
        return asdict(self)
