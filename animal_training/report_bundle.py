"""Portable report folders containing results, figures and examples only."""

import argparse
import json
from pathlib import Path
import re
import shutil
import zipfile


REPORT_SUFFIXES = {".json", ".csv", ".png", ".html"}


def report_archive_path(directory):
    directory = Path(directory)
    model_name = directory.parent.name.removesuffix("_output")
    label = {"vit_b_16": "ViT", "vit": "ViT"}.get(model_name.lower(), model_name)
    return directory.parent.parent / (label + "_output.zip")


def compress_report_bundle(directory):
    """Compress the report copy; write atomically so interrupted ZIPs are not final results."""
    directory = Path(directory)
    archive = report_archive_path(directory)
    temporary = archive.with_name(archive.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipped:
            for path in sorted(directory.rglob("*")):
                if path.is_file() and path.suffix.lower() in REPORT_SUFFIXES | {".md"}:
                    # Preserve <model>_output/<experiment ID>/ when unzipping elsewhere.
                    zipped.write(path, path.relative_to(directory.parent.parent))
        temporary.replace(archive)
    finally:
        if temporary.exists():
            temporary.unlink()
    return archive


def export_report_bundle(source, *, output_root=None):
    """Copy one completed experiment/group to <model>_output/<experiment ID>."""
    source = Path(source).resolve()
    grouped = (source / "multi_seed_summary.json").is_file()
    summary_file = source / ("multi_seed_summary.json" if grouped else "summary.json")
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    model_name = summary["model_name"]
    experiment_id = summary["group_id"] if grouped else summary["experiment_id"]
    for value in (model_name, experiment_id):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            raise ValueError("Report model name and experiment ID must be plain identifiers")
    if grouped and summary.get("status") not in {"completed", "partial"}:
        raise ValueError("Group report must contain completed seed results")
    root = Path(output_root).resolve() if output_root is not None else source.parent.parent
    destination = root / f"{model_name}_output" / experiment_id
    if destination == source or source in destination.parents:
        raise ValueError("Report destination must be outside the original experiment directory")
    marker = destination / "report_bundle.json"
    previous = {}
    if destination.exists():
        previous = json.loads(marker.read_text()) if marker.is_file() else {}
        if previous.get("source_directory") != str(source):
            raise FileExistsError(f"Report directory belongs to another experiment: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    if grouped:
        for seed in previous.get("seeds", []):
            if type(seed) is int and seed not in summary["seeds"]:
                stale = destination / f"seed_{seed}"
                if stale.is_dir():
                    shutil.rmtree(stale)

    def copy_files(folder, target, *, recursive):
        paths = folder.rglob("*") if recursive else folder.iterdir()
        for path in paths:
            if path.is_file() and path.suffix.lower() in REPORT_SUFFIXES:
                copied = target / path.relative_to(folder)
                copied.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, copied)

    copy_files(source, destination, recursive=not grouped)
    if grouped:
        # Interrupted attempts, logs and worker configs are not report inputs.
        for run in summary["runs"]:
            directory = f"seed_{run['seed']}"
            if run["directory"] != directory:
                raise ValueError("Unexpected seed report directory")
            copy_files(source / directory, destination / directory, recursive=True)
    metadata = {
        "schema_version": 1, "model_name": model_name, "experiment_id": experiment_id,
        "source_directory": str(source), "kind": "multi_seed" if grouped else "single_seed",
        "status": summary.get("status", "completed"),
        "seeds": summary.get("seeds", [summary.get("seed")]),
        "contains_checkpoints": False,
    }
    marker.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    guide = (
        f"# {model_name}: {experiment_id}\n\n"
        "This folder is a portable copy of report results; it contains no model checkpoints.\n"
        "JSON/CSV accuracy and F1 values use the 0–1 scale. Graphs use percentages.\n\n"
        + ("Open `report.html` for the complete overview. `multi_seed_summary.json` contains\n"
           "means and sample standard deviations; `seed_results.csv` has one row per seed.\n"
           "`seed_<seed>/` contains individual metrics, figures, predictions and annotated errors.\n"
           "All seeds are included equally; no seed is selected using test performance.\n"
           if grouped else
           "See `summary.json`, `metrics.csv`, `class_metrics.csv`, the PNG figures,\n"
           "`predictions.csv` and `misclassified_examples/` for the individual result.\n")
        + "\nThe original training directory remains separate.\n"
    )
    (destination / "README.md").write_text(guide, encoding="utf-8")
    compress_report_bundle(destination)
    return destination


def unique_summary_paths(roots, filename):
    """Find summaries once even when roots include original and report copies."""
    paths = set()
    for root in map(Path, roots):
        paths.update([root.resolve()] if root.is_file() else
                     (path.resolve() for path in root.rglob(filename)))
    unique = {}
    for path in sorted(paths):
        identity = str(path)
        for parent in (path.parent, path.parent.parent):
            marker = parent / "report_bundle.json"
            if marker.is_file():
                metadata = json.loads(marker.read_text(encoding="utf-8"))
                identity = str(Path(metadata["source_directory"]) / path.relative_to(parent))
                break
        unique.setdefault(identity, path)
    return sorted(unique.values())


def main():
    parser = argparse.ArgumentParser(description="Collect existing results into a checkpoint-free report folder")
    parser.add_argument("source", type=Path, help="single experiment or multi-seed group directory")
    parser.add_argument("--output-root", type=Path, help="default: original output root")
    args = parser.parse_args()
    report = export_report_bundle(args.source, output_root=args.output_root)
    print(f"Report folder: {report}")
    print(f"Report ZIP: {report_archive_path(report)}")


if __name__ == "__main__":
    main()
