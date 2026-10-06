"""Atomic checkpoint writes and explicit compatibility checks."""

from dataclasses import asdict
import os
from pathlib import Path
import tempfile

import torch


def _optimizer_parameter_names(model, optimizer):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return [[names[id(parameter)] for parameter in group["params"]]
            for group in optimizer.param_groups]


def save_checkpoint(path, model, optimizer, epoch, score, config, class_to_idx, preprocessing):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 2,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "optimizer_class": type(optimizer).__name__,
        "optimizer_parameter_names": _optimizer_parameter_names(model, optimizer),
        "epoch": epoch,
        "selection_score": score,
        "config": config.to_dict(),
        "class_to_idx": class_to_idx,
        "feature_dim": model.backbone.feature_dim,
        "preprocessing": asdict(preprocessing),
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path, model, *, class_to_idx, preprocessing, optimizer=None, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format_version") not in {1, 2}:
        raise ValueError("Unsupported checkpoint format")
    if payload["class_to_idx"] != class_to_idx:
        raise ValueError("Checkpoint class mapping differs from the dataset")
    if payload["feature_dim"] != model.backbone.feature_dim:
        raise ValueError("Checkpoint feature_dim differs from the backbone")
    if payload["preprocessing"] != asdict(preprocessing):
        raise ValueError("Checkpoint preprocessing differs from the current transforms")
    if optimizer is not None:
        saved_class = payload.get("optimizer_class", payload["config"].get("optimizer", "Adam"))
        if saved_class != type(optimizer).__name__:
            raise ValueError("Checkpoint optimizer class differs from the current optimizer")
        if ("optimizer_parameter_names" in payload
                and payload["optimizer_parameter_names"] != _optimizer_parameter_names(model, optimizer)):
            raise ValueError("Checkpoint optimizer parameters differ from the current fine-tuning policy")
    model.load_state_dict(payload["model_state"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    return payload
