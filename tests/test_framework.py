"""Contract, freeze semantics, metrics, dataset integrity and checkpoint regression tests."""

from dataclasses import replace
import csv
import os
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from animal_training.backbone import Preprocessing
from animal_training.checkpoint import load_checkpoint, save_checkpoint
from animal_training.config import CLASSES, Config
from animal_training.data import AnimalDataset, build_dataloaders, inverse_frequency_weights, read_splits
from animal_training.dummy import DummyBackbone
from animal_training.metrics import ClassificationMetrics
from animal_training.model import AnimalClassifier
from animal_training.trainer import Trainer, seed_everything


DATA_ROOT = Path(os.environ.get("ANIMAL_DATA_ROOT", Path(__file__).resolve().parents[1] / "dataset"))
HAS_REAL_DATA = (DATA_ROOT / "annotation.csv").is_file()


def make_fixture_dataset(root):
    """Small annotated images so ordinary unit tests also work in a code-only clone."""
    for split in ("train", "val", "test"):
        image_dir = root / split
        image_dir.mkdir()
        rows = []
        for class_index, label in enumerate(CLASSES):
            count = class_index + 1 if split == "train" else 1
            for sample in range(count):
                name = f"{split}_{class_index}_{sample}.jpg"
                Image.new("RGB", (16, 12), (class_index * 25, sample * 10, 80)).save(image_dir / name)
                rows.append({"filename": name, "label": label})
        csv_path = root / "annotation.csv" if split == "train" else image_dir / "label.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["filename", "label"])
            writer.writeheader()
            writer.writerows(rows)


class BatchNormBackbone(nn.Module):
    feature_dim = 3
    preprocessing = Preprocessing()

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.BatchNorm2d(3), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.projection = nn.Linear(3, 3)

    def forward(self, images):
        return self.projection(self.encoder(images))


class ModelTests(unittest.TestCase):
    def test_native_dimensions_and_raw_logits(self):
        for dim in (17, 53, 768):
            model = AnimalClassifier(DummyBackbone(dim))
            with torch.no_grad():
                model.classifier.weight.zero_()
                model.classifier.bias.fill_(2)
            logits = model(torch.randn(2, 3, 12, 12))
            self.assertEqual(model.classifier.in_features, dim)
            self.assertEqual(tuple(logits.shape), (2, 8))
            torch.testing.assert_close(logits, torch.full((2, 8), 2.0))

    def test_reject_unpooled_tokens_and_bad_metadata(self):
        class Tokens(DummyBackbone):
            def forward(self, images):
                return torch.zeros(len(images), 4, self.feature_dim)

        with self.assertRaisesRegex(ValueError, "pool"):
            AnimalClassifier(Tokens())(torch.randn(2, 3, 10, 10))
        dummy = DummyBackbone()
        dummy.feature_dim = 0
        with self.assertRaisesRegex(ValueError, "feature_dim"):
            AnimalClassifier(dummy)
        with self.assertRaisesRegex(ValueError, "float32"):
            AnimalClassifier(DummyBackbone())(torch.randn(2, 3, 10, 10).double())

    def test_classifier_freeze_preserves_batchnorm_and_parameters(self):
        model = AnimalClassifier(BatchNormBackbone())
        before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
        head_before = model.classifier.weight.detach().clone()
        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.01)
        model.train()
        optimizer.zero_grad()
        nn.CrossEntropyLoss()(model(torch.randn(4, 3, 8, 8)), torch.tensor([0, 1, 2, 3])).backward()
        optimizer.step()
        self.assertFalse(model.backbone.training)
        self.assertTrue(model.classifier.training)
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        self.assertFalse(torch.equal(head_before, model.classifier.weight))
        for name, value in before.items():
            torch.testing.assert_close(value, model.backbone.state_dict()[name], rtol=0, atol=0)

    def test_partial_and_full_tuning(self):
        model = AnimalClassifier(BatchNormBackbone(), tuning="partial", trainable_modules=["projection"])
        self.assertFalse(model.backbone.encoder.training)
        self.assertTrue(model.backbone.projection.training)
        self.assertTrue(all(not p.requires_grad for p in model.backbone.encoder.parameters()))
        model(torch.randn(4, 3, 8, 8)).sum().backward()
        self.assertIsNotNone(model.backbone.projection.weight.grad)
        model.eval()
        self.assertFalse(model.backbone.projection.training)
        model.train()
        self.assertTrue(model.backbone.projection.training)
        full = AnimalClassifier(BatchNormBackbone(), tuning="full")
        self.assertTrue(all(p.requires_grad for p in full.backbone.parameters()))
        self.assertTrue(full.backbone.encoder.training)
        full(torch.randn(4, 3, 8, 8)).sum().backward()
        self.assertIsNotNone(full.backbone.encoder[0].weight.grad)
        with self.assertRaises(AttributeError):
            AnimalClassifier(BatchNormBackbone(), tuning="partial", trainable_modules=["missing"])


class MetricsTests(unittest.TestCase):
    def test_known_confusion_matrix_and_absent_classes(self):
        labels = torch.tensor([0, 0, 1, 2])
        predictions = torch.tensor([0, 1, 1, 1])
        logits = torch.nn.functional.one_hot(predictions, 8).float()
        metrics = ClassificationMetrics(CLASSES)
        metrics.update(logits[:2], labels[:2])
        metrics.update(logits[2:], labels[2:])
        result = metrics.compute()
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["num_samples"], 4)
        self.assertEqual(result["confusion_matrix"][0][:3], [1, 1, 0])
        self.assertAlmostEqual(result["class_wise"]["dog"]["f1"], 2 / 3)
        self.assertAlmostEqual(result["class_wise"]["cat"]["precision"], 1 / 3)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0.5) / 8)
        self.assertAlmostEqual(result["weighted_f1"], (2 * 2 / 3 + 0.5) / 4)
        self.assertEqual(result["class_wise"]["wolf"]["f1"], 0)

    def test_weighted_loss_aggregation_across_unequal_batches(self):
        with tempfile.TemporaryDirectory() as output:
            config = Config(output_dir=output, device="cpu")
            spec = Preprocessing()
            weights = torch.arange(1, 9, dtype=torch.float32)
            model = AnimalClassifier(DummyBackbone())
            trainer = Trainer(model, config, class_to_idx={c: i for i, c in enumerate(CLASSES)},
                              preprocessing=spec, loss_weights=weights)
            images = torch.randn(7, 3, 8, 8)
            labels = torch.tensor([0, 1, 2, 3, 4, 5, 7])
            model.eval()
            with torch.no_grad():
                expected = nn.CrossEntropyLoss(weight=weights)(model(images), labels).item()
            result = trainer.evaluate(DataLoader(TensorDataset(images, labels), batch_size=3))
            self.assertAlmostEqual(result["loss"], expected, places=6)


class DatasetTests(unittest.TestCase):
    @unittest.skipUnless(HAS_REAL_DATA, "Real dataset unavailable; set ANIMAL_DATA_ROOT for integration checks")
    def test_real_csv_mapping_distribution_and_preprocessing(self):
        config = Config(data_root=str(DATA_ROOT), device="cpu")
        bundle = build_dataloaders(config, Preprocessing())
        self.assertEqual([len(d) for d in bundle.datasets.values()], [730, 159, 157])
        for dataset in bundle.datasets.values():
            self.assertEqual(dataset.class_to_idx, {name: i for i, name in enumerate(CLASSES)})
        self.assertEqual(bundle.datasets["train"].class_counts["dog"], 376)
        self.assertEqual(bundle.datasets["train"].class_counts["squirrel"], 11)
        images, labels = next(iter(bundle.loaders["val"]))
        self.assertEqual(tuple(images.shape), (32, 3, 224, 224))
        self.assertEqual(labels.dtype, torch.long)
        custom_spec = Preprocessing(input_size=(32, 48), mean=(0, 0, 0), std=(1, 1, 1), resize_size=None)
        custom = build_dataloaders(config, custom_spec)
        self.assertEqual(tuple(next(iter(custom.loaders["val"]))[0].shape), (32, 3, 32, 48))

    @unittest.skipUnless(HAS_REAL_DATA, "Real dataset unavailable; set ANIMAL_DATA_ROOT for integration checks")
    def test_balancing_uses_training_counts_only(self):
        sampler_bundle = build_dataloaders(Config(data_root=str(DATA_ROOT), imbalance="sampler"), Preprocessing())
        weights = inverse_frequency_weights(sampler_bundle.datasets["train"])
        self.assertAlmostEqual(weights[0].item(), 730 / (8 * 376), places=6)
        self.assertIsInstance(sampler_bundle.loaders["train"].sampler, WeightedRandomSampler)
        self.assertNotIsInstance(sampler_bundle.loaders["val"].sampler, WeightedRandomSampler)
        self.assertNotIsInstance(sampler_bundle.loaders["test"].sampler, WeightedRandomSampler)
        self.assertIsNone(sampler_bundle.loss_weights)
        loss_bundle = build_dataloaders(Config(data_root=str(DATA_ROOT), imbalance="loss"), Preprocessing())
        torch.testing.assert_close(loss_bundle.loss_weights, weights)

    def test_fixture_dataset_pipeline_without_external_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            root.mkdir()
            make_fixture_dataset(root)
            config = Config(data_root=str(root), device="cpu", epochs=1, batch_size=8,
                            output_dir=str(Path(temporary) / "run"), imbalance="loss")
            backbone = DummyBackbone(23)
            backbone.preprocessing = Preprocessing(input_size=(12, 16), resize_size=None)
            bundle = build_dataloaders(config, backbone.preprocessing)
            torch.testing.assert_close(bundle.loss_weights, 36 / (8 * torch.arange(1, 9).float()))
            trainer = Trainer(AnimalClassifier(backbone), config,
                              class_to_idx=bundle.class_to_idx, preprocessing=bundle.preprocessing,
                              loss_weights=bundle.loss_weights)
            result = trainer.fit(bundle.loaders["train"], bundle.loaders["val"], max_train_batches=1)
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(trainer.evaluate(bundle.loaders["test"])["num_samples"], 8)

    def test_split_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split in ("train", "val", "test"):
                (root / split).mkdir()
                name = "same.jpg" if split != "test" else "different.jpg"
                Image.new("RGB", (4, 4)).save(root / split / name)
                csv_path = root / "annotation.csv" if split == "train" else root / split / "label.csv"
                csv_path.write_text(f"filename,label\n{name},dog\n")
            with self.assertRaisesRegex(ValueError, "overlap across splits"):
                read_splits(root)

    def test_csv_integrity_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "train").mkdir()
            Image.new("RGB", (4, 4)).save(root / "train/one.jpg")
            csv_path = root / "annotation.csv"
            csv_path.write_text("filename,label\none.jpg,unknown\n")
            with self.assertRaisesRegex(ValueError, "Unknown label"):
                AnimalDataset(root, "train")
            csv_path.write_text("filename,label\none.jpg,dog\none.jpg,cat\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                AnimalDataset(root, "train")
            csv_path.write_text("filename,label\nmissing.jpg,dog\n")
            with self.assertRaises(FileNotFoundError):
                AnimalDataset(root, "train")
            csv_path.write_text("filename,label\none.jpg,dog\n")
            Image.new("RGB", (4, 4)).save(root / "train/unlisted.jpg")
            with self.assertRaisesRegex(ValueError, "without CSV labels"):
                AnimalDataset(root, "train")


class CheckpointTests(unittest.TestCase):
    def test_validation_selects_and_restores_best_epoch(self):
        class ControlledTrainer(Trainer):
            current_epoch = 0

            def _run_epoch(self, loader, *, training, max_batches=None):
                if training:
                    self.current_epoch += 1
                    with torch.no_grad():
                        self.model.classifier.bias.fill_(self.current_epoch)
                    return {"loss": 1.0}
                return {"loss": 1.0, "macro_f1": 0.8 if self.current_epoch == 1 else 0.2}

        with tempfile.TemporaryDirectory() as temporary:
            mapping = {name: i for i, name in enumerate(CLASSES)}
            model = AnimalClassifier(DummyBackbone())
            trainer = ControlledTrainer(model, Config(epochs=2, device="cpu", output_dir=temporary),
                                        class_to_idx=mapping, preprocessing=Preprocessing())
            result = trainer.fit(object(), object())
            self.assertEqual(result["best_epoch"], 1)
            torch.testing.assert_close(model.classifier.bias, torch.ones(8))
            best = torch.load(Path(temporary) / "best.pt", weights_only=True)
            last = torch.load(Path(temporary) / "last.pt", weights_only=True)
            self.assertEqual(best["epoch"], 1)
            self.assertEqual(last["epoch"], 2)
            torch.testing.assert_close(last["model_state"]["classifier.bias"], torch.full((8,), 2.0))

    def test_roundtrip_and_incompatible_metadata(self):
        seed_everything(42)
        mapping = {name: i for i, name in enumerate(CLASSES)}
        spec = Preprocessing()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "best.pt"
            config = Config(output_dir=temporary)
            model = AnimalClassifier(DummyBackbone(53))
            optimizer = torch.optim.Adam(model.classifier.parameters())
            images = torch.randn(3, 3, 8, 8)
            nn.CrossEntropyLoss()(model(images), torch.tensor([0, 1, 2])).backward()
            optimizer.step()
            save_checkpoint(path, model, optimizer, 1, 0.3, config, mapping, spec)
            fresh = AnimalClassifier(DummyBackbone(53))
            fresh_optimizer = torch.optim.Adam(fresh.classifier.parameters())
            load_checkpoint(path, fresh, class_to_idx=mapping, preprocessing=spec, optimizer=fresh_optimizer)
            torch.testing.assert_close(fresh(images), model(images))
            self.assertTrue(fresh_optimizer.state_dict()["state"])
            with self.assertRaisesRegex(ValueError, "class mapping"):
                load_checkpoint(path, fresh, class_to_idx={}, preprocessing=spec)
            with self.assertRaisesRegex(ValueError, "feature_dim"):
                load_checkpoint(path, AnimalClassifier(DummyBackbone(17)), class_to_idx=mapping, preprocessing=spec)
            with self.assertRaisesRegex(ValueError, "preprocessing"):
                load_checkpoint(path, fresh, class_to_idx=mapping, preprocessing=replace(spec, mean=(0, 0, 0)))
            wrong_optimizer = torch.optim.SGD(fresh.classifier.parameters(), lr=0.1)
            with self.assertRaisesRegex(ValueError, "optimizer class"):
                load_checkpoint(path, fresh, class_to_idx=mapping, preprocessing=spec, optimizer=wrong_optimizer)
            reordered = torch.optim.Adam(list(reversed(list(fresh.classifier.parameters()))))
            with self.assertRaisesRegex(ValueError, "optimizer parameters"):
                load_checkpoint(path, fresh, class_to_idx=mapping, preprocessing=spec, optimizer=reordered)

    def test_legacy_checkpoint_remains_loadable(self):
        mapping = {name: i for i, name in enumerate(CLASSES)}
        spec = Preprocessing()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.pt"
            model = AnimalClassifier(DummyBackbone())
            optimizer = torch.optim.Adam(model.classifier.parameters())
            save_checkpoint(path, model, optimizer, 1, 0.1, Config(), mapping, spec)
            payload = torch.load(path, weights_only=True)
            payload["format_version"] = 1
            payload.pop("optimizer_class")
            payload.pop("optimizer_parameter_names")
            torch.save(payload, path)
            loaded = load_checkpoint(path, model, class_to_idx=mapping, preprocessing=spec, optimizer=optimizer)
            self.assertEqual(loaded["format_version"], 1)


class ConfigurationTests(unittest.TestCase):
    def test_invalid_settings_fail_before_training(self):
        for values in ({"learning_rate": float("nan")}, {"learning_rate": float("inf")},
                       {"input_size": (224.5, 224)}, {"num_classes": 0, "classes": ()},
                       {"batch_size": True}, {"epochs": 1.5}, {"seed": -1}, {"seed": 2**32},
                       {"loss_kwargs": {"size_average": False}},
                       {"optimizer_kwargs": {"params": []}}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Config(**values)

    def test_optimizer_and_loss_can_be_changed(self):
        config = Config(device="cpu", optimizer="SGD", optimizer_kwargs={"momentum": 0.9},
                        loss_kwargs={"label_smoothing": 0.1})
        trainer = Trainer(AnimalClassifier(DummyBackbone()), config,
                          class_to_idx={name: i for i, name in enumerate(CLASSES)},
                          preprocessing=Preprocessing())
        self.assertIsInstance(trainer.optimizer, torch.optim.SGD)
        self.assertEqual(trainer.criterion.label_smoothing, 0.1)
        margin_config = replace(config, loss="MultiMarginLoss", loss_kwargs={})
        margin = Trainer(AnimalClassifier(DummyBackbone()), margin_config,
                         class_to_idx=trainer.class_to_idx, preprocessing=Preprocessing())
        self.assertIsInstance(margin.criterion, nn.MultiMarginLoss)
        with self.assertRaisesRegex(ValueError, "mean reduction"):
            Config(loss_kwargs={"reduction": "sum"})


if __name__ == "__main__":
    unittest.main()
