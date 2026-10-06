"""Compare summary JSON files and optionally collect portable lightweight artifacts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil


COLUMNS = {
    "Model": "model_name", "Test Accuracy": "test_accuracy", "Macro F1": "test_macro_f1",
    "Weighted F1": "test_weighted_f1", "Training Time": "total_training_time_sec",
    "Total Parameters": "total_parameters", "Trainable Parameters": "trainable_parameters",
    "Peak GPU Memory": "peak_gpu_memory_mb",
    "Seed": "seed",
    "Experiment ID": "experiment_id", "Git Branch": "git_branch", "Git Commit": "git_commit_hash",
}
LIGHTWEIGHT_FILES = (
    "summary.json", "config.json", "metrics.csv", "class_metrics.csv",
    "preprocessing.json", "data_summary.json",
    "predictions.csv",
)


def compare_experiments(roots, output, export_dir=None, include_smoke=False):
    paths = set()
    for root in map(Path, roots):
        paths.update([root.resolve()] if root.is_file() else
                     (path.resolve() for path in root.rglob("summary.json")))
    rows = []
    for path in sorted(paths):
        if "interrupted_attempts" in path.parts:
            continue
        with path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        if not isinstance(summary, dict) or "model_name" not in summary:
            raise ValueError(f"Invalid experiment summary: {path}")
        if summary.get("smoke_test") and not include_smoke:
            continue
        if summary.get("experiment_group") and not (path.parent / "completion.json").is_file():
            continue
        rows.append({**{column: summary.get(key) for column, key in COLUMNS.items()},
                     "Summary Path": str(path)})
        if export_dir:
            label = f"{summary['model_name']}__{summary.get('experiment_id') or path.parent.name}"
            label = re.sub(r"[^A-Za-z0-9_.-]", "_", label)
            # Source path digest prevents overwriting same-named experiments from different branches.
            destination = Path(export_dir) / (label + "__" + hashlib.sha256(str(path).encode()).hexdigest()[:8])
            destination.mkdir(parents=True, exist_ok=True)
            for filename in LIGHTWEIGHT_FILES:
                source = path.parent / filename
                if source.is_file() and source.resolve() != (destination / filename).resolve():
                    shutil.copy2(source, destination / filename)
    if not rows:
        raise ValueError("No experiment summaries found (smoke runs are excluded by default)")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*COLUMNS, "Summary Path"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def compare_seed_groups(roots, output, export_dir=None):
    from .seed_reports import GROUP_LIGHTWEIGHT_FILES

    paths = set()
    for root in map(Path, roots):
        paths.update([root.resolve()] if root.is_file() else
                     (path.resolve() for path in root.rglob("multi_seed_summary.json")))
    rows = []
    for path in sorted(paths):
        with path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        if summary.get("status") != "completed":
            continue
        row = {"Model": summary["model_name"], "Group ID": summary["group_id"],
               "Runs": summary["num_runs"], "Seeds": ",".join(map(str, summary["seeds"]))}
        for label, key in (
            ("Test Accuracy", "test_accuracy"), ("Macro F1", "test_macro_f1"),
            ("Weighted F1", "test_weighted_f1"), ("Training Time", "total_training_time_sec"),
            ("Peak GPU Memory", "peak_gpu_memory_mb"),
        ):
            result = summary["statistics"][key]
            row[f"{label} Mean"] = result["mean"]
            row[f"{label} Std"] = result["std"]
        row.update({"Total Parameters": summary["total_parameters"],
                    "Trainable Parameters": summary["trainable_parameters"],
                    "Git Commit": summary["git_commit_hash"], "Summary Path": str(path)})
        rows.append(row)
        if export_dir:
            label = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{summary['model_name']}__{summary['group_id']}")
            destination = Path(export_dir) / (label + "__" + hashlib.sha256(str(path).encode()).hexdigest()[:8])
            destination.mkdir(parents=True, exist_ok=True)
            for filename in GROUP_LIGHTWEIGHT_FILES:
                source = path.parent / filename
                if source.is_file() and source.resolve() != (destination / filename).resolve():
                    shutil.copy2(source, destination / filename)
    if not rows:
        raise ValueError("No completed multi-seed groups found")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compare experiment summaries without loading any model")
    parser.add_argument("--roots", nargs="+", default=["outputs"])
    parser.add_argument("--output", default="reports/comparison.csv")
    parser.add_argument("--export-dir", help="copy lightweight JSON/CSV artifacts here; excludes checkpoints/images")
    parser.add_argument("--include-smoke", action="store_true")
    parser.add_argument("--grouped", action="store_true", help="one row per seed group with means and sample SDs")
    args = parser.parse_args()
    try:
        rows = (compare_seed_groups(args.roots, args.output, args.export_dir) if args.grouped else
                compare_experiments(args.roots, args.output, args.export_dir, args.include_smoke))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(rows)} experiment(s) to {args.output}")


if __name__ == "__main__":
    main()
