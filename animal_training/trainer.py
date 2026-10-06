"""Training and validation without knowledge of backbone architecture."""

import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from .checkpoint import load_checkpoint, save_checkpoint
from .metrics import ClassificationMetrics


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


class Trainer:
    def __init__(self, model, config, *, class_to_idx, preprocessing, loss_weights=None):
        self.config = config
        self.device = resolve_device(config.device)
        self.model = model.to(self.device)
        self.class_to_idx = dict(class_to_idx)
        if self.class_to_idx != {name: i for i, name in enumerate(config.classes)}:
            raise ValueError("Dataset class mapping must match config.classes")
        self.preprocessing = preprocessing
        loss_kwargs = dict(config.loss_kwargs)
        if loss_weights is not None:
            loss_kwargs["weight"] = loss_weights.to(self.device)
        self.criterion = getattr(nn, config.loss)(**loss_kwargs)
        self.optimizer = getattr(torch.optim, config.optimizer)(
            (p for p in model.parameters() if p.requires_grad), lr=config.learning_rate,
            **config.optimizer_kwargs)
        self.output_dir = Path(config.output_dir)

    def _run_epoch(self, loader, *, training, max_batches=None):
        if max_batches is not None and max_batches < 1:
            raise ValueError("max_batches must be positive")
        self.model.train(training)
        metrics = ClassificationMetrics(self.config.classes)
        loss_sum = 0.0
        loss_denominator = 0.0
        with torch.set_grad_enabled(training):
            for batch_index, (images, labels) in enumerate(loader):
                if max_batches is not None and batch_index >= max_batches:
                    break
                if labels.ndim != 1 or labels.dtype != torch.long or len(labels) != len(images):
                    raise ValueError("Batch labels must be long [B]")
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                if training:
                    loss.backward()
                    self.optimizer.step()
                denominator = (float(self.criterion.weight[labels].sum())
                               if isinstance(self.criterion, nn.CrossEntropyLoss)
                               and self.criterion.weight is not None else len(labels))
                loss_sum += float(loss.detach()) * denominator
                loss_denominator += denominator
                metrics.update(logits, labels)
        result = metrics.compute()
        result["loss"] = loss_sum / loss_denominator
        return result

    def evaluate(self, loader, *, max_batches=None):
        return self._run_epoch(loader, training=False, max_batches=max_batches)

    def fit(self, train_loader, val_loader, *, max_train_batches=None):
        # No test loader is accepted here: checkpoint selection uses validation only.
        self.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.output_dir / "config.json", self.config.to_dict())
        best_score = float("-inf")
        best_epoch = None
        history = []
        for epoch in range(1, self.config.epochs + 1):
            train = self._run_epoch(train_loader, training=True, max_batches=max_train_batches)
            validation = self.evaluate(val_loader)
            score = validation[self.config.selection_metric]
            history.append({"epoch": epoch, "train": train, "validation": validation})
            save_checkpoint(self.output_dir / "last.pt", self.model, self.optimizer, epoch,
                            score, self.config, self.class_to_idx, self.preprocessing)
            if score > best_score:
                best_score, best_epoch = score, epoch
                save_checkpoint(self.output_dir / "best.pt", self.model, self.optimizer, epoch,
                                score, self.config, self.class_to_idx, self.preprocessing)
            write_json(self.output_dir / "history.json", history)
            print(f"epoch={epoch} train_loss={train['loss']:.4f} "
                  f"val_loss={validation['loss']:.4f} "
                  f"val_{self.config.selection_metric}={score:.4f}", flush=True)
        # Final evaluation always starts from the best validation checkpoint.
        load_checkpoint(self.output_dir / "best.pt", self.model,
                        class_to_idx=self.class_to_idx, preprocessing=self.preprocessing,
                        optimizer=self.optimizer, device=self.device)
        return {"best_epoch": best_epoch, "best_score": best_score, "history": history}
