"""End-to-end artifact contract and cross-backbone reproducibility checks."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from PIL import Image
import torch

from animal_training.cli import setup
from animal_training.compare import compare_experiments
from animal_training.config import CLASSES, Config
from animal_training.reporting import EPOCH_FIELDS, git_metadata
from test_framework import make_fixture_dataset


class ReportingTests(unittest.TestCase):
    def test_model_initialization_does_not_change_augmentation_or_shuffle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "dataset").mkdir()
            make_fixture_dataset(root / "dataset")
            batches = []
            for workers in (0, 2):
                for dimension in (17, 53):
                    config = Config(data_root=str(root / "dataset"), output_dir=str(root / "outputs"),
                                    backbone="animal_training.dummy:create_backbone",
                                    backbone_kwargs={"feature_dim": dimension}, input_size=(12, 16),
                                    num_workers=workers, device="cpu")
                    data, _trainer = setup(config)
                    batches.append(next(iter(data.loaders["train"])))
                torch.testing.assert_close(batches[-2][0], batches[-1][0], rtol=0, atol=0)
                torch.testing.assert_close(batches[-2][1], batches[-1][1], rtol=0, atol=0)

    def test_cli_artifacts_and_comparison_for_two_feature_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "dataset").mkdir()
            make_fixture_dataset(root / "dataset")
            summaries = []
            for dimension in (17, 53):
                command = [
                    sys.executable, "-m", "animal_training", "train", "--single-seed",
                    "--data-root", str(root / "dataset"), "--output-dir", str(root / "outputs"),
                    "--backbone", "animal_training.dummy:create_backbone", "--backbone-kwargs",
                    json.dumps({"feature_dim": dimension}), "--model-name", f"model_{dimension}",
                    "--experiment-id", "contract", "--input-size", "12", "16", "--epochs", "2",
                    "--batch-size", "8", "--device", "cpu", "--max-misclassified-examples", "2",
                ]
                subprocess.run(command, check=True, capture_output=True, text=True, timeout=90)
                directory = root / "outputs" / f"model_{dimension}" / "contract"
                summary = json.loads((directory / "summary.json").read_text())
                summaries.append(summary)
                history = json.loads((directory / "history.json").read_text())
                best = max(history, key=lambda row: row["validation"]["macro_f1"])
                self.assertEqual(summary["best_epoch"], best["epoch"])
                self.assertEqual(summary["val_macro_f1"], best["validation"]["macro_f1"])
                self.assertEqual(summary["val_accuracy"], best["validation"]["accuracy"])
                with (directory / "metrics.csv").open() as handle:
                    reader = csv.DictReader(handle)
                    self.assertEqual(tuple(reader.fieldnames), EPOCH_FIELDS)
                    rows = list(reader)
                self.assertEqual(len(rows), 2)
                total = sum(float(row["epoch_time_sec"]) for row in rows)
                self.assertEqual(summary["total_training_time_sec"], total)
                self.assertEqual(summary["average_epoch_time_sec"], total / 2)
                self.assertEqual(summary["trainable_parameters"], dimension * 8 + 8)
                self.assertEqual(summary["total_parameters"], dimension * 4 + dimension * 8 + 8)
                self.assertIsNone(summary["peak_gpu_memory_mb"])
                self.assertGreater(summary["inference_time_per_image"], 0)
                self.assertGreater(summary["images_per_second"], 0)
                self.assertGreater(summary["checkpoint_size_mb"], 0)
                saved = Config.from_json(directory / "config.json")
                self.assertEqual(saved.model_name, f"model_{dimension}")
                config = json.loads((directory / "config.json").read_text())
                self.assertEqual(config["preprocessing"]["input_size"], [12, 16])
                self.assertEqual(set(config["experiment_metadata"]["dataset_splits"]), {"train", "val", "test"})
                with (directory / "class_metrics.csv").open() as handle:
                    class_rows = list(csv.DictReader(handle))
                self.assertEqual([row["class"] for row in class_rows], list(CLASSES))
                self.assertEqual(sum(int(row["support"]) for row in class_rows), 8)
                for row in class_rows:
                    self.assertEqual(float(row["f1"]), summary["class_metrics"][row["class"]]["f1"])
                for filename in ("learning_curves.png", "class_f1.png", "confusion_matrix.png",
                                 "class_distribution.png"):
                    with Image.open(directory / filename) as image:
                        image.verify()
                with (directory / "misclassified_examples/examples.csv").open() as handle:
                    examples = list(csv.DictReader(handle))
                self.assertGreater(len(examples), 0)
                self.assertLessEqual(len(examples), 2)
                for example in examples:
                    self.assertNotEqual(example["ground_truth"], example["prediction"])
                    self.assertTrue(0 <= float(example["prediction_confidence"]) <= 1)
                    self.assertTrue((directory / "misclassified_examples" / example["file"]).is_file())
                checkpoint = torch.load(directory / "best_model.pt", weights_only=True)
                self.assertEqual(checkpoint["epoch"], best["epoch"])
                report = root / "outputs" / f"model_{dimension}_output" / "contract"
                self.assertEqual(json.loads((report / "summary.json").read_text()), summary)
                self.assertTrue((report / "misclassified_examples" / examples[0]["file"]).is_file())
                self.assertFalse(list(report.rglob("*.pt")))
                with zipfile.ZipFile(root / "outputs" / f"model_{dimension}_output.zip") as zipped:
                    self.assertIsNone(zipped.testzip())
                    self.assertFalse(any(name.endswith((".pt", ".pth")) for name in zipped.namelist()))
                    archived_summary = zipped.read(f"model_{dimension}_output/contract/summary.json")
                    self.assertEqual(json.loads(archived_summary), summary)
                # Explicit IDs must never overwrite an earlier experiment.
                duplicate = subprocess.run(command, capture_output=True, text=True, timeout=30)
                self.assertNotEqual(duplicate.returncode, 0)
            self.assertEqual(set(summaries[0]), set(summaries[1]))
            output = root / "reports/comparison.csv"
            exported = root / "reports/experiments"
            rows = compare_experiments([root / "outputs"], output, exported)
            self.assertEqual(len(rows), 2)
            # Report copies can be compared alone and do not double-count original runs.
            report_rows = compare_experiments([root / "outputs/model_17_output", root / "outputs/model_53_output"],
                                             root / "reports/report_comparison.csv")
            self.assertEqual(len(report_rows), 2)
            self.assertEqual(len(list(exported.rglob("summary.json"))), 2)
            self.assertFalse(list(exported.rglob("*.pt")))
            self.assertFalse(list(exported.rglob("*.png")))

    def test_non_git_environment_and_smoke_filter(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual(git_metadata(root), {"git_branch": None, "git_commit_hash": None, "git_dirty": None})
            (root / "summary.json").write_text(json.dumps({"model_name": "dummy", "smoke_test": True}))
            with self.assertRaisesRegex(ValueError, "No experiment"):
                compare_experiments([root], root / "comparison.csv")
            self.assertEqual(len(compare_experiments([root], root / "comparison.csv", include_smoke=True)), 1)


if __name__ == "__main__":
    unittest.main()
