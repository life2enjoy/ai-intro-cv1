"""Shared experiment artifacts; independent of any backbone architecture."""

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import subprocess
import uuid

import numpy as np
import torch


EPOCH_FIELDS = (
    "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
    "val_macro_f1", "val_weighted_f1", "learning_rate", "epoch_time_sec",
)


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def git_metadata(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]

    def read(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), *args], stderr=subprocess.DEVNULL,
                text=True, timeout=5).strip() or None
        except (OSError, subprocess.SubprocessError):
            return None

    commit = read("rev-parse", "HEAD")
    branch = read("symbolic-ref", "--quiet", "--short", "HEAD")
    status = read("status", "--porcelain") if commit else None
    return {"git_branch": branch, "git_commit_hash": commit,
            "git_dirty": bool(status) if commit else None}


def environment_metadata(device):
    packages = {}
    for package in ("torch", "torchvision", "numpy", "Pillow", "matplotlib"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": packages, "device": str(device), "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_num_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def create_experiment_directory(config, *, parent=None):
    """CLI output_dir is a root; Trainer.output_dir remains an exact run directory."""
    name = config.model_name or config.backbone.split(":")[0].rsplit(".", 1)[-1]
    run_id = config.experiment_id or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8])
    # Reuse Config validation also for names inferred from module paths.
    from dataclasses import replace
    replace(config, model_name=name, experiment_id=run_id)
    destination = (Path(parent) if parent is not None else Path(config.output_dir) / name) / run_id
    destination.mkdir(parents=True, exist_ok=False)
    config.model_name, config.experiment_id = name, run_id
    config.output_dir = str(destination)
    return destination


def dataset_metadata(data):
    splits = {}
    for split, dataset in data.datasets.items():
        # Fingerprint the ordered membership/labels AND image bytes. No source files change.
        digest = hashlib.sha256()
        for row in dataset.records:
            digest.update((row["filename"] + "\0" + row["label"] + "\n").encode())
            with (dataset.image_dir / row["filename"]).open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        splits[split] = {
            "size": len(dataset), "class_counts": dataset.class_counts,
            "sha256": digest.hexdigest(),
            "annotation_sha256": hashlib.sha256(dataset.csv_path.read_bytes()).hexdigest(),
        }
    return splits


def effective_config(trainer, metadata=None):
    return {
        **trainer.config.to_dict(), "preprocessing": asdict(trainer.preprocessing),
        "transforms": {
            "train": {"crop": "RandomResizedCrop", "scale": [0.08, 1.0],
                      "ratio": [0.75, 4 / 3], "horizontal_flip_probability": 0.5},
            "val_test": {"resize": trainer.preprocessing.resize_size
                         or trainer.preprocessing.input_size, "crop": "CenterCrop"},
            "antialias": True, "normalization": "(RGB / 255 - mean) / std",
        },
        "experiment_metadata": metadata or trainer.metadata,
    }


def save_plots(output, history, test, data_summary, model_name, examples, preprocessing):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(figure, name):
        figure.tight_layout()
        figure.savefig(output / name, dpi=180, bbox_inches="tight")
        plt.close(figure)

    classes = test["class_order"]
    if history:
        epochs = [row["epoch"] for row in history]
        figure, axes = plt.subplots(1, 3, figsize=(17, 4.5))
        for axis, metric, title in zip(axes[:2], ("loss", "accuracy"), ("Loss", "Accuracy")):
            axis.plot(epochs, [row["train"][metric] for row in history], label="Train")
            axis.plot(epochs, [row["validation"][metric] for row in history], label="Validation")
            axis.set(title=title, xlabel="Epoch", ylabel=title)
            axis.legend()
        axes[2].plot(epochs, [row["validation"]["macro_f1"] for row in history],
                     label="Validation Macro F1", color="tab:green")
        axes[2].set(title="Validation Macro F1", xlabel="Epoch", ylabel="Macro F1", ylim=(0, 1))
        axes[2].legend()
        for axis in axes:
            axis.grid(alpha=0.25)
            axis.set_xticks(epochs if len(epochs) <= 20 else epochs[::max(1, len(epochs) // 10)])
        figure.suptitle(f"{model_name} — Learning Curves")
        save(figure, "learning_curves.png")

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(classes, [test["class_wise"][name]["f1"] for name in classes], label="Test F1")
    axis.set(title=f"{model_name} — Test Class-wise F1", xlabel="Class", ylabel="F1", ylim=(0, 1))
    axis.legend()
    axis.tick_params(axis="x", rotation=35)
    save(figure, "class_f1.png")

    matrix = np.asarray(test["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(9, 8))
    heatmap = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(heatmap, ax=axis, label="Number of images")
    axis.set(title=f"{model_name} — Test Confusion Matrix", xlabel="Predicted class",
             ylabel="Ground truth class", xticks=range(len(classes)), yticks=range(len(classes)),
             xticklabels=classes, yticklabels=classes)
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
    for i in range(len(classes)):
        for j in range(len(classes)):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center",
                      color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    save(figure, "confusion_matrix.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    positions = np.arange(len(classes))
    for offset, split in enumerate(("train", "val", "test")):
        axis.bar(positions + (offset - 1) * 0.25,
                 [data_summary[split]["class_counts"][name] for name in classes],
                 width=0.25, label=split.capitalize())
    axis.set(title="Dataset Class Distribution", xlabel="Class", ylabel="Number of images",
             xticks=positions, xticklabels=classes)
    axis.tick_params(axis="x", rotation=35)
    axis.legend()
    save(figure, "class_distribution.png")

    directory = output / "misclassified_examples"
    directory.mkdir(exist_ok=True)
    example_rows = []
    mean = torch.tensor(preprocessing.mean).view(3, 1, 1)
    std = torch.tensor(preprocessing.std).view(3, 1, 1)
    for index, (image, truth, prediction, confidence) in enumerate(examples):
        pixels = (image * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        filename = f"example_{index:03d}.png"
        figure, axis = plt.subplots(figsize=(5, 5))
        axis.imshow(pixels)
        axis.set_title(f"Ground Truth: {classes[truth]}\nPrediction: {classes[prediction]}\n"
                       f"Prediction Confidence: {confidence:.2%}")
        axis.axis("off")
        figure.tight_layout()
        figure.savefig(directory / filename, dpi=140, bbox_inches="tight")
        plt.close(figure)
        example_rows.append({"file": filename, "ground_truth": classes[truth],
                             "prediction": classes[prediction], "prediction_confidence": confidence})
    write_csv(directory / "examples.csv",
              ("file", "ground_truth", "prediction", "prediction_confidence"), example_rows)


def finish_experiment(trainer, data, test, fit=None, checkpoint_path=None):
    from .trainer import write_json

    output = trainer.output_dir
    output.mkdir(parents=True, exist_ok=True)
    history = fit["history"] if fit else []
    best_epoch = fit["best_epoch"] if fit else None
    best_validation = next((row["validation"] for row in history if row["epoch"] == best_epoch), {})
    checkpoint = Path(checkpoint_path) if checkpoint_path else output / "best.pt"
    resources = fit or {}
    summary = {
        "schema_version": 1, "model_name": trainer.config.model_name
        or trainer.config.backbone.split(":")[0].rsplit(".", 1)[-1],
        "experiment_id": trainer.config.experiment_id,
        "experiment_group": trainer.metadata.get("experiment_group"),
        "feature_dim": trainer.model.backbone.feature_dim, "fine_tuning_mode": trainer.config.tuning,
        "best_epoch": best_epoch, "selection_metric": trainer.config.selection_metric,
        "val_accuracy": best_validation.get("accuracy"), "val_macro_f1": best_validation.get("macro_f1"),
        "test_accuracy": test["accuracy"], "test_macro_f1": test["macro_f1"],
        "test_weighted_f1": test["weighted_f1"], "class_metrics": test["class_wise"],
        "total_parameters": sum(p.numel() for p in trainer.model.parameters()),
        "trainable_parameters": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
        "total_training_time_sec": resources.get("total_training_time_sec"),
        "average_epoch_time_sec": resources.get("average_epoch_time_sec"),
        "inference_time_per_image": trainer.test_efficiency.get("inference_time_per_image"),
        "images_per_second": trainer.test_efficiency.get("images_per_second"),
        "peak_gpu_memory_mb": resources.get("peak_gpu_memory_mb"),
        "checkpoint_size_mb": checkpoint.stat().st_size / (1024 ** 2) if checkpoint.is_file() else None,
        "seed": trainer.config.seed,
        **{key: trainer.metadata.get(key) for key in ("git_branch", "git_commit_hash", "git_dirty")},
        "timing_method": "synchronized train+validation per epoch; excludes checkpoint/report I/O; "
        "inference is warmed-up model forward only, excluding transfers and DataLoader",
        "inference_warmup_batches": trainer.config.inference_warmup_batches,
        "parameter_count_scope": "backbone and classifier; unique parameter tensors; excludes buffers",
        "smoke_test": trainer.metadata.get("smoke_test", False),
    }
    write_json(output / "config.json", effective_config(trainer))
    write_json(output / "summary.json", summary)
    write_json(output / "test_metrics.json", test)
    write_csv(output / "class_metrics.csv", ("class", "precision", "recall", "f1", "support"),
              [{"class": name, **test["class_wise"][name]} for name in test["class_order"]])
    prediction_fields = ("sample_index", "filename", "ground_truth", "prediction", "prediction_confidence",
                         *(f"probability_{name}" for name in trainer.config.classes))
    write_csv(output / "predictions.csv", prediction_fields, trainer.test_predictions)
    save_plots(output, history, test, data.summary(), summary["model_name"],
               trainer.test_examples, trainer.preprocessing)
    if not trainer.metadata.get("experiment_group"):
        from .report_bundle import export_report_bundle, report_archive_path
        report = export_report_bundle(output)
        print(f"Report folder: {report}\nReport ZIP: {report_archive_path(report)}", flush=True)
    return summary
