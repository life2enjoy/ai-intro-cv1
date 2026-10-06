"""CLI training defaults to ten independent seeds; smoke remains a single run."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from PIL import Image
import torch

from .backbone import load_backbone
from .checkpoint import load_checkpoint
from .config import Config
from .data import build_dataloaders, read_splits
from .model import AnimalClassifier
from .reporting import create_experiment_directory, dataset_metadata, effective_config, finish_experiment
from .trainer import Trainer, seed_everything, write_json


def parser():
    result = argparse.ArgumentParser(description="Animal classification training framework")
    commands = result.add_subparsers(dest="command", required=True)
    for name in ("inspect", "train", "evaluate", "smoke", "multi-seed"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path)
        command.add_argument("--data-root")
        command.add_argument("--output-dir")
        if name == "inspect":
            command.add_argument("--verify-images", action="store_true")
            continue
        command.add_argument("--backbone", help="module:create_backbone")
        command.add_argument("--model-name", help="shared result label, e.g. vit_b_16")
        command.add_argument("--experiment-id", help="optional unique run identifier")
        command.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None)
        command.add_argument("--max-misclassified-examples", type=int)
        command.add_argument("--inference-warmup-batches", type=int)
        command.add_argument("--backbone-kwargs", type=json.loads, help="JSON object")
        command.add_argument("--input-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
        command.add_argument("--classes", nargs="+")
        command.add_argument("--num-classes", type=int)
        policy = command.add_mutually_exclusive_group()
        policy.add_argument("--tuning", choices=["classifier", "partial", "full"])
        policy.add_argument("--freeze-backbone", action=argparse.BooleanOptionalAction,
                            default=None, help="alias for classifier/full tuning")
        command.add_argument("--trainable-modules", nargs="+")
        command.add_argument("--learning-rate", type=float)
        command.add_argument("--loss", choices=["CrossEntropyLoss", "MultiMarginLoss"])
        command.add_argument("--loss-kwargs", type=json.loads)
        command.add_argument("--optimizer", choices=["Adam", "AdamW", "SGD"])
        command.add_argument("--optimizer-kwargs", type=json.loads)
        command.add_argument("--batch-size", type=int)
        command.add_argument("--epochs", type=int)
        command.add_argument("--seed", type=int)
        command.add_argument("--num-workers", type=int)
        command.add_argument("--device")
        command.add_argument("--imbalance", choices=["none", "loss", "sampler"])
        command.add_argument("--selection-metric", choices=["accuracy", "macro_f1", "weighted_f1"])
        if name in {"train", "multi-seed"}:
            command.add_argument("--seeds", type=int, nargs="+", help="explicit seed list")
            command.add_argument("--num-runs", type=int, default=10,
                                 help="number of independent runs (default: 10, starting at --seed)")
            command.add_argument("--group-id")
            command.add_argument("--resume", action="store_true",
                                 help="skip completed seeds in this group; requires --group-id")
        if name == "train":
            command.add_argument("--single-seed", action="store_true",
                                 help="run once using --seed instead of the default ten-seed experiment")
        if name == "evaluate":
            command.add_argument("--checkpoint", type=Path, required=True)
        if name == "smoke":
            command.add_argument("--max-train-batches", type=int, default=2)
    return result


def make_config(args):
    values = Config.from_json(args.config).to_dict() if args.config else Config().to_dict()
    if args.command == "smoke":
        values.update(backbone="animal_training.dummy:create_backbone",
                      backbone_kwargs={"feature_dim": 17}, epochs=1, model_name="dummy")
    for name in tuple(values):
        value = getattr(args, name, None)
        if value is not None:
            values[name] = value
    if getattr(args, "classes", None) is not None and args.num_classes is None:
        values["num_classes"] = len(args.classes)
    if getattr(args, "freeze_backbone", None) is not None:
        values["tuning"] = "classifier" if args.freeze_backbone else "full"
    if args.command == "smoke":
        # Smoke is explicitly a DummyBackbone check, never a pretrained-model run.
        values.update(backbone="animal_training.dummy:create_backbone", epochs=1)
    return Config(**values)


def inspect_dataset(config, verify_images=False):
    datasets = read_splits(config.data_root, config.classes)
    summary = {"class_to_idx": datasets["train"].class_to_idx, "splits": {}}
    for split, dataset in datasets.items():
        summary["splits"][split] = {"size": len(dataset), "csv": str(dataset.csv_path),
                                     "class_counts": dataset.class_counts}
        if verify_images:
            for row in dataset.records:
                with Image.open(dataset.image_dir / row["filename"]) as image:
                    image.load()
            summary["splits"][split]["decoded_images"] = len(dataset)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def setup(config, *, experiment_parent=None):
    seed_everything(config.seed, config.deterministic)
    backbone = load_backbone(config.backbone, **config.backbone_kwargs)
    data = build_dataloaders(config, backbone.preprocessing)
    model = AnimalClassifier(backbone, config.num_classes, config.tuning, config.trainable_modules)
    create_experiment_directory(config, parent=experiment_parent)
    trainer = Trainer(model, config, class_to_idx=data.class_to_idx,
                      preprocessing=data.preprocessing, loss_weights=data.loss_weights)
    trainer.metadata["dataset_splits"] = dataset_metadata(data)
    # Model initialization consumes a different number of RNG draws for each architecture.
    # Reset augmentation RNGs after initialization, keeping shuffled split generators independent.
    seed_everything(config.seed, config.deterministic)
    write_json(trainer.output_dir / "config.json", effective_config(trainer))
    return data, trainer


def run_smoke(config, data, trainer, max_train_batches):
    images, labels = next(iter(data.loaders["train"]))
    assert images.dtype == torch.float32 and images.shape[1:] == (3, *data.preprocessing.input_size)
    assert labels.dtype == torch.long and labels.shape == (len(images),)
    model = trainer.model
    model.eval()
    with torch.no_grad():
        logits = model(images.to(trainer.device))
    assert logits.shape == (len(images), config.num_classes)
    backbone_before = {name: value.detach().clone() for name, value in model.backbone.state_dict().items()}
    head_before = model.classifier.weight.detach().clone()
    fit = trainer.fit(data.loaders["train"], data.loaders["val"], max_train_batches=max_train_batches)
    assert not torch.equal(head_before, model.classifier.weight)
    assert model.classifier.weight.grad is not None
    assert torch.isfinite(model.classifier.weight.grad).all()
    if config.tuning == "classifier":
        assert all(torch.equal(value, model.backbone.state_dict()[name])
                   for name, value in backbone_before.items())
        assert all(parameter.grad is None for parameter in model.backbone.parameters())
    else:
        trainable = [(name, parameter) for name, parameter in model.backbone.named_parameters()
                     if parameter.requires_grad]
        assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for _, parameter in trainable)
        assert any(not torch.equal(backbone_before[name], parameter) for name, parameter in trainable)
        assert all(torch.equal(backbone_before[name], parameter)
                   for name, parameter in model.backbone.named_parameters() if not parameter.requires_grad)
    # Test is read only after validation selected and restored the best checkpoint.
    test = trainer.evaluate_test(data.loaders["test"])
    assert test["num_samples"] == len(data.datasets["test"])
    assert sum(map(sum, test["confusion_matrix"])) == test["num_samples"]
    assert fit["history"][0]["validation"]["num_samples"] == len(data.datasets["val"])
    fresh = AnimalClassifier(load_backbone(config.backbone, **config.backbone_kwargs),
                            config.num_classes, config.tuning, config.trainable_modules).to(trainer.device)
    fresh_optimizer = Trainer(fresh, config, class_to_idx=data.class_to_idx,
                              preprocessing=data.preprocessing, loss_weights=data.loss_weights).optimizer
    payload = load_checkpoint(trainer.output_dir / "best.pt", fresh,
                              class_to_idx=data.class_to_idx, preprocessing=data.preprocessing,
                              optimizer=fresh_optimizer, device=trainer.device)
    fresh.eval()
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(fresh(images.to(trainer.device)), model(images.to(trainer.device)))
    restored_optimizer = fresh_optimizer.state_dict()
    assert restored_optimizer["param_groups"] == payload["optimizer_state"]["param_groups"]
    assert restored_optimizer["state"].keys() == payload["optimizer_state"]["state"].keys()
    for parameter, state in restored_optimizer["state"].items():
        for key, value in state.items():
            expected = payload["optimizer_state"]["state"][parameter][key]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, expected)
            else:
                assert value == expected
    report = {
        "status": "passed", "backbone": "DummyBackbone (random, test only)",
        "feature_dim": model.backbone.feature_dim, "device": str(trainer.device),
        "input_shape": list(images.shape), "logits_shape": list(logits.shape),
        "train_samples": fit["history"][0]["train"]["num_samples"],
        "validation_samples": fit["history"][0]["validation"]["num_samples"],
        "test_samples": test["num_samples"], "train_loss": fit["history"][0]["train"]["loss"],
        "best_epoch": payload["epoch"],
        "checks": {"forward": True, "finite_loss": True, "backward": True,
                   "head_updated": True, "metrics": True, "checkpoint_model_roundtrip": True,
                   "checkpoint_optimizer_restore": True,
                   **({"frozen_backbone_unchanged": True} if config.tuning == "classifier"
                      else {"trainable_backbone_updated": True, "frozen_parameters_unchanged": True})},
        "test_metrics": test,
    }
    write_json(trainer.output_dir / "test_metrics.json", test)
    summary = finish_experiment(trainer, data, test, fit)
    required_files = (
        "config.json", "metrics.csv", "summary.json", "best_model.pt", "learning_curves.png",
        "confusion_matrix.png", "class_metrics.csv", "class_f1.png", "class_distribution.png",
        "misclassified_examples/examples.csv",
    )
    assert all((trainer.output_dir / name).is_file() for name in required_files)
    assert summary["total_parameters"] >= summary["trainable_parameters"] > 0
    assert summary["total_training_time_sec"] > 0 and summary["average_epoch_time_sec"] > 0
    report["checks"].update({"experiment_artifacts": True, "timing": True, "parameters": True,
                             "git_metadata_keys": all(key in summary for key in
                                                      ("git_branch", "git_commit_hash"))})
    write_json(trainer.output_dir / "smoke_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    argument_parser = parser()
    args = argument_parser.parse_args()
    try:
        config = make_config(args)
        if args.command == "inspect":
            return inspect_dataset(config, args.verify_images)
        if args.command == "train" and args.single_seed:
            if args.seeds is not None or args.group_id or args.resume or args.num_runs != 10:
                raise ValueError("--single-seed cannot be combined with --seeds, --group-id, "
                                 "--resume or --num-runs; use --seed and --experiment-id")
        if args.command == "multi-seed" or (args.command == "train" and not args.single_seed):
            from .multiseed import run_seed_experiments
            return run_seed_experiments(config, seeds=args.seeds, num_runs=args.num_runs,
                                        group_id=args.group_id, resume=args.resume)
        data, trainer = setup(config)
        trainer.metadata["smoke_test"] = args.command == "smoke"
        write_json(trainer.output_dir / "data_summary.json", data.summary())
        write_json(trainer.output_dir / "preprocessing.json", asdict(data.preprocessing))
        print(f"backbone={config.backbone} feature_dim={trainer.model.backbone.feature_dim} "
              f"device={trainer.device} classes={data.class_to_idx} output={trainer.output_dir}", flush=True)
        if args.command == "smoke":
            return run_smoke(config, data, trainer, args.max_train_batches)
        if args.command == "train":
            fit = trainer.fit(data.loaders["train"], data.loaders["val"])
        else:
            load_checkpoint(args.checkpoint, trainer.model, class_to_idx=data.class_to_idx,
                            preprocessing=data.preprocessing, device=trainer.device)
            fit = None
            trainer.metadata["evaluation_checkpoint"] = str(args.checkpoint)
        test = trainer.evaluate_test(data.loaders["test"])
        finish_experiment(trainer, data, test, fit,
                          args.checkpoint if args.command == "evaluate" else None)
        print(f"test_accuracy={test['accuracy']:.4f} test_macro_f1={test['macro_f1']:.4f}", flush=True)
        return test
    except (ValueError, TypeError, ImportError, AttributeError, FileNotFoundError, FileExistsError) as exc:
        argument_parser.error(str(exc))
