"""Training and validation without knowledge of backbone architecture."""

import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import SequentialSampler

from .checkpoint import load_checkpoint, save_checkpoint
from .metrics import ClassificationMetrics
from .reporting import EPOCH_FIELDS, effective_config, environment_metadata, git_metadata, write_csv


def seed_everything(seed, deterministic=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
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
        self.metadata = {**git_metadata(), "environment": environment_metadata(self.device)}
        self.test_examples = []
        self.test_predictions = []
        self.test_efficiency = {}

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _run_epoch(self, loader, *, training, max_batches=None, collect_test=False):
        if max_batches is not None and max_batches < 1:
            raise ValueError("max_batches must be positive")
        self.model.train(training)
        metrics = ClassificationMetrics(self.config.classes)
        loss_sum = 0.0
        loss_denominator = 0.0
        inference_seconds = 0.0
        inference_images = 0
        if collect_test:
            self.test_examples = []
            self.test_predictions = []
            self.test_efficiency = {}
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
                if collect_test:
                    if batch_index == 0:
                        for _ in range(self.config.inference_warmup_batches):
                            self.model(images)
                    self._synchronize()
                    forward_start = time.perf_counter()
                logits = self.model(images)
                if collect_test:
                    self._synchronize()
                    inference_seconds += time.perf_counter() - forward_start
                    inference_images += len(images)
                    probabilities = logits.detach().softmax(dim=1).cpu()
                    confidence, predictions = probabilities.max(dim=1)
                    truths = labels.detach().cpu()
                    start_index = len(self.test_predictions)
                    records = (getattr(loader.dataset, "records", None)
                               if isinstance(loader.sampler, SequentialSampler) else None)
                    for index in range(len(images)):
                        sample_index = start_index + index
                        self.test_predictions.append({
                            "sample_index": sample_index,
                            "filename": records[sample_index]["filename"] if records else None,
                            "ground_truth": self.config.classes[int(truths[index])],
                            "prediction": self.config.classes[int(predictions[index])],
                            "prediction_confidence": float(confidence[index]),
                            **{f"probability_{name}": float(probabilities[index, class_index])
                               for class_index, name in enumerate(self.config.classes)},
                        })
                    remaining = self.config.max_misclassified_examples - len(self.test_examples)
                    if remaining > 0:
                        errors = (predictions != truths).nonzero(as_tuple=True)[0][:remaining]
                        for index in errors.tolist():
                            self.test_examples.append((images[index].detach().cpu().clone(), int(truths[index]),
                                                       int(predictions[index]), float(confidence[index])))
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
        if collect_test:
            self.test_efficiency = {
                "inference_time_per_image": inference_seconds / inference_images,
                "images_per_second": inference_images / inference_seconds if inference_seconds > 0 else None,
            }
        return result

    def evaluate(self, loader, *, max_batches=None):
        return self._run_epoch(loader, training=False, max_batches=max_batches)

    def evaluate_test(self, loader):
        """Single final test pass, with forward timing and bounded qualitative examples."""
        return self._run_epoch(loader, training=False, collect_test=True)

    def fit(self, train_loader, val_loader, *, max_train_batches=None):
        # No test loader is accepted here: checkpoint selection uses validation only.
        self.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.output_dir / "config.json", effective_config(self))
        best_score = float("-inf")
        best_epoch = None
        history = []
        epoch_rows = []
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        for epoch in range(1, self.config.epochs + 1):
            learning_rate = self.optimizer.param_groups[0]["lr"]
            self._synchronize()
            epoch_start = time.perf_counter()
            train = self._run_epoch(train_loader, training=True, max_batches=max_train_batches)
            validation = self.evaluate(val_loader)
            self._synchronize()
            epoch_seconds = time.perf_counter() - epoch_start
            score = validation[self.config.selection_metric]
            history.append({"epoch": epoch, "train": train, "validation": validation,
                            "learning_rate": learning_rate, "epoch_time_sec": epoch_seconds})
            epoch_rows.append({
                "epoch": epoch, "train_loss": train["loss"], "train_accuracy": train.get("accuracy"),
                "val_loss": validation["loss"], "val_accuracy": validation.get("accuracy"),
                "val_macro_f1": validation.get("macro_f1"), "val_weighted_f1": validation.get("weighted_f1"),
                "learning_rate": learning_rate, "epoch_time_sec": epoch_seconds,
            })
            save_checkpoint(self.output_dir / "last.pt", self.model, self.optimizer, epoch,
                            score, self.config, self.class_to_idx, self.preprocessing)
            if score > best_score:
                best_score, best_epoch = score, epoch
                save_checkpoint(self.output_dir / "best.pt", self.model, self.optimizer, epoch,
                                score, self.config, self.class_to_idx, self.preprocessing)
            write_json(self.output_dir / "history.json", history)
            write_csv(self.output_dir / "metrics.csv", EPOCH_FIELDS, epoch_rows)
            print(f"epoch={epoch} train_loss={train['loss']:.4f} "
                  f"val_loss={validation['loss']:.4f} "
                  f"val_{self.config.selection_metric}={score:.4f}", flush=True)
        peak_memory = (torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
                       if self.device.type == "cuda" else None)
        # Keep the existing checkpoint name and provide the common report-friendly alias.
        alias = self.output_dir / "best_model.pt"
        alias.unlink(missing_ok=True)
        try:
            os.link(self.output_dir / "best.pt", alias)
        except OSError:
            import shutil
            shutil.copyfile(self.output_dir / "best.pt", alias)
        # Final evaluation always starts from the best validation checkpoint.
        load_checkpoint(self.output_dir / "best.pt", self.model,
                        class_to_idx=self.class_to_idx, preprocessing=self.preprocessing,
                        optimizer=self.optimizer, device=self.device)
        total_seconds = sum(row["epoch_time_sec"] for row in epoch_rows)
        return {"best_epoch": best_epoch, "best_score": best_score, "history": history,
                "total_training_time_sec": total_seconds,
                "average_epoch_time_sec": total_seconds / len(epoch_rows),
                "peak_gpu_memory_mb": peak_memory}
