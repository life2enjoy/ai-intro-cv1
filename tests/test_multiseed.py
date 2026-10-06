"""Independent seed execution, fair aggregation, recovery and output contract."""

from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from PIL import Image

from animal_training.compare import compare_seed_groups
from animal_training.config import Config
from animal_training.multiseed import run_seed_experiments, seed_list
from animal_training.seed_reports import aggregate_seed_group, read_csv, statistics
from test_framework import make_fixture_dataset


class MultiSeedTests(unittest.TestCase):
    def test_train_defaults_to_ten_runs_and_alias_is_preserved(self):
        from animal_training.cli import main, parser

        for command in ("train", "multi-seed"):
            with self.subTest(command=command), patch.object(sys, "argv", ["animal_training", command]), \
                    patch("animal_training.multiseed.run_seed_experiments", return_value={}) as run, \
                    patch("animal_training.cli.setup") as setup:
                main()
                config = run.call_args.args[0]
                self.assertEqual(config.seed, 42)
                self.assertEqual(run.call_args.kwargs["num_runs"], 10)
                self.assertEqual(seed_list(config, num_runs=run.call_args.kwargs["num_runs"]),
                                 list(range(42, 52)))
                setup.assert_not_called()
        self.assertTrue(parser().parse_args(["train", "--single-seed", "--seed", "7"]).single_seed)
        with patch.object(sys, "argv", ["animal_training", "train", "--single-seed", "--seeds", "1"]), \
                self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)

    def test_default_seeds_validation_and_sample_statistics(self):
        self.assertEqual(seed_list(Config()), list(range(42, 52)))
        for values in ([42, 42], [], [-1], [2**32], [True]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                seed_list(Config(), seeds=values)
        with self.assertRaises(ValueError):
            seed_list(Config(seed=2**32 - 1), num_runs=2)
        result = statistics([1, 3, None])
        self.assertEqual((result["mean"], result["n"]), (2, 2))
        self.assertAlmostEqual(result["std"], math.sqrt(2))
        self.assertIsNone(statistics([1])["std"])
        self.assertEqual(statistics([None])["n"], 0)
        with self.assertRaises(ValueError):
            statistics([float("nan")])

    def test_two_seed_cli_reports_resume_and_fairness_checks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            dataset.mkdir()
            make_fixture_dataset(dataset)
            config = Config(data_root=str(dataset), output_dir=str(root / "outputs"),
                            model_name="fixture", backbone="animal_training.dummy:create_backbone",
                            backbone_kwargs={"feature_dim": 17}, input_size=(12, 16),
                            device="cpu", epochs=2, batch_size=8, max_misclassified_examples=1)
            config_path = root / "input.json"
            config_path.write_text(json.dumps(config.to_dict()))
            command = [sys.executable, "-m", "animal_training", "train", "--config", str(config_path),
                       "--seeds", "42", "43", "--group-id", "contract"]
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
            group = root / "outputs/fixture/contract"
            summary = json.loads((group / "multi_seed_summary.json").read_text())
            manifest = json.loads((group / "manifest.json").read_text())
            self.assertEqual(summary["seeds"], [42, 43])
            self.assertEqual(summary["num_runs"], 2)
            self.assertEqual(manifest["status"], "completed")
            per_seed = [json.loads((group / f"seed_{seed}/summary.json").read_text()) for seed in (42, 43)]
            self.assertEqual(summary["statistics"]["test_macro_f1"],
                             statistics([row["test_macro_f1"] for row in per_seed]))
            self.assertIsNone(summary["statistics"]["peak_gpu_memory_mb"]["mean"])
            self.assertEqual(summary["statistics"]["peak_gpu_memory_mb"]["n"], 0)
            self.assertEqual(len(read_csv(group / "metrics_aggregate.csv")), 2)
            self.assertEqual(len(read_csv(group / "class_metrics_aggregate.csv")), 8)
            errors = read_csv(group / "misclassification_frequency.csv")
            self.assertEqual(len(errors), 8)
            self.assertTrue(all(int(row["num_runs"]) == 2 for row in errors))
            for seed in (42, 43):
                predictions = read_csv(group / f"seed_{seed}/predictions.csv")
                self.assertEqual(len(predictions), 8)
                self.assertTrue(all(row["filename"] for row in predictions))
                self.assertEqual(list(predictions[0])[5:], [f"probability_{name}" for name in config.classes])
                self.assertAlmostEqual(sum(float(predictions[0][f"probability_{name}"])
                                           for name in config.classes), 1, places=6)
            for filename in ("seed_performance.png", "performance_distribution.png", "learning_curves_aggregate.png",
                             "class_f1_aggregate.png", "confusion_matrix_mean.png", "confusion_matrix_normalized.png",
                             "class_distribution.png", "efficiency.png"):
                with Image.open(group / filename) as image:
                    image.verify()
            self.assertIn("42", (group / "report.html").read_text())
            report = root / "outputs/fixture_output/contract"
            self.assertEqual(json.loads((report / "multi_seed_summary.json").read_text()), summary)
            self.assertEqual(json.loads((report / "manifest.json").read_text())["status"], "completed")
            self.assertFalse(list(report.rglob("*.pt")))
            self.assertFalse((report / "worker_configs").exists())
            self.assertFalse((report / "logs").exists())
            with zipfile.ZipFile(root / "outputs/fixture_output.zip") as zipped:
                self.assertIsNone(zipped.testzip())
                names = zipped.namelist()
                self.assertFalse(any(name.endswith((".pt", ".pth")) for name in names))
                self.assertIn("fixture_output/contract/report.html", names)
                self.assertIn("fixture_output/contract/seed_42/predictions.csv", names)
                self.assertIn("fixture_output/contract/seed_43/class_f1.png", names)
                extracted = root / "portable"
                zipped.extractall(extracted)
            portable = extracted / "fixture_output/contract"
            import re
            for link in re.findall(r'''(?:href|src)=["']([^"']+)["']''', (portable / "report.html").read_text()):
                self.assertTrue((portable / link).is_file(), link)
            portable_rows = compare_seed_groups([extracted], root / "portable_comparison.csv")
            self.assertEqual(len(portable_rows), 1)
            mtimes = [(group / f"seed_{seed}/summary.json").stat().st_mtime_ns for seed in (42, 43)]
            subprocess.run(command + ["--resume"], check=True, capture_output=True, text=True, timeout=60)
            self.assertEqual(mtimes, [(group / f"seed_{seed}/summary.json").stat().st_mtime_ns for seed in (42, 43)])
            with self.assertRaisesRegex(ValueError, "Resume config"):
                run_seed_experiments(replace(config, learning_rate=0.02), seeds=[42, 43], group_id="contract", resume=True)
            rows = compare_seed_groups([root / "outputs"], root / "comparison.csv", root / "exported")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["Runs"], 2)
            self.assertFalse(list((root / "exported").rglob("*.pt")))
            # Aggregation must not silently mix epochs/configs or different datasets.
            saved_path = group / "seed_43/config.json"
            saved = json.loads(saved_path.read_text())
            saved["experiment_metadata"]["dataset_splits"]["test"]["sha256"] = "different"
            saved_path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "Cannot mix"):
                aggregate_seed_group(group)
            # Partial reporting is opt-in, labeled, and excluded from grouped comparisons.
            manifest["runs"][1]["status"] = "failed"
            (group / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                aggregate_seed_group(group)
            partial = aggregate_seed_group(group, allow_partial=True)
            self.assertEqual((partial["status"], partial["num_runs"], partial["expected_runs"]), ("partial", 1, 2))
            from animal_training.report_bundle import export_report_bundle
            export_report_bundle(group)
            self.assertFalse((report / "seed_43").exists())
            self.assertEqual(json.loads((report / "report_bundle.json").read_text())["status"], "partial")
            with zipfile.ZipFile(root / "outputs/fixture_output.zip") as zipped:
                self.assertFalse(any("/seed_43/" in name for name in zipped.namelist()))
            with self.assertRaisesRegex(ValueError, "No completed"):
                compare_seed_groups([root / "outputs"], root / "comparison.csv")


if __name__ == "__main__":
    unittest.main()
