"""python -m animal_training {inspect,train,evaluate,smoke}."""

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
from .trainer import Trainer, seed_everything, write_json


def parser():
    result = argparse.ArgumentParser(description="Animal classification training framework")
    commands = result.add_subparsers(dest="command", required=True)
    for name in ("inspect", "train", "evaluate", "smoke"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path)
        command.add_argument("--data-root")
        command.add_argument("--output-dir")
        if name == "inspect":
            command.add_argument("--verify-images", action="store_true")
            continue
        command.add_argument("--backbone", help="module:create_backbone")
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
        if name == "evaluate":
            command.add_argument("--checkpoint", type=Path, required=True)
        if name == "smoke":
            command.add_argument("--max-train-batches", type=int, default=2)
    return result


def make_config(args):
    values = Config.from_json(args.config).to_dict() if args.config else Config().to_dict()
    if args.command == "smoke":
        values.update(backbone="animal_training.dummy:create_backbone",
                      backbone_kwargs={"feature_dim": 17}, epochs=1, output_dir="runs/smoke")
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


def setup(config):
    seed_everything(config.seed)
    backbone = load_backbone(config.backbone, **config.backbone_kwargs)
    data = build_dataloaders(config, backbone.preprocessing)
    model = AnimalClassifier(backbone, config.num_classes, config.tuning, config.trainable_modules)
    trainer = Trainer(model, config, class_to_idx=data.class_to_idx,
                      preprocessing=data.preprocessing, loss_weights=data.loss_weights)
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
    test = trainer.evaluate(data.loaders["test"])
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
        data, trainer = setup(config)
        write_json(trainer.output_dir / "data_summary.json", data.summary())
        write_json(trainer.output_dir / "preprocessing.json", asdict(data.preprocessing))
        print(f"backbone={config.backbone} feature_dim={trainer.model.backbone.feature_dim} "
              f"device={trainer.device} classes={data.class_to_idx}", flush=True)
        if args.command == "smoke":
            return run_smoke(config, data, trainer, args.max_train_batches)
        if args.command == "train":
            trainer.fit(data.loaders["train"], data.loaders["val"])
        else:
            load_checkpoint(args.checkpoint, trainer.model, class_to_idx=data.class_to_idx,
                            preprocessing=data.preprocessing, device=trainer.device)
        test = trainer.evaluate(data.loaders["test"])
        write_json(trainer.output_dir / "test_metrics.json", test)
        print(f"test_accuracy={test['accuracy']:.4f} test_macro_f1={test['macro_f1']:.4f}", flush=True)
        return test
    except (ValueError, TypeError, ImportError, AttributeError, FileNotFoundError) as exc:
        argument_parser.error(str(exc))
