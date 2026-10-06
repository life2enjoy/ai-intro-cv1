"""Sequential independent seed runs using the existing setup, Trainer and reports."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from .config import Config
from .reporting import git_metadata
from .trainer import write_json


def write_manifest(path, payload):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, payload)
    os.replace(temporary, path)


def seed_list(config, seeds=None, num_runs=10):
    if type(num_runs) is not int or num_runs < 1:
        raise ValueError("num_runs must be a positive integer")
    values = list(seeds) if seeds is not None else list(range(config.seed, config.seed + num_runs))
    if not values or len(set(values)) != len(values):
        raise ValueError("seeds must be a nonempty list of unique integers")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in values):
        raise ValueError("seeds must be integers in [0, 2**32)")
    return values


def run_worker(config_path, group_id):
    from .cli import setup
    from .reporting import finish_experiment

    config = Config.from_json(config_path)
    data, trainer = setup(config, experiment_parent=config.output_dir)
    trainer.metadata["experiment_group"] = group_id
    write_json(trainer.output_dir / "data_summary.json", data.summary())
    write_json(trainer.output_dir / "preprocessing.json", asdict(data.preprocessing))
    fit = trainer.fit(data.loaders["train"], data.loaders["val"])
    test = trainer.evaluate_test(data.loaders["test"])
    finish_experiment(trainer, data, test, fit)
    # Written last: a summary alone does not prove graphs/CSVs finished successfully.
    write_json(trainer.output_dir / "completion.json",
               {"status": "completed", "seed": config.seed, "experiment_group": group_id})
    print(f"seed={config.seed} completed test_accuracy={test['accuracy']:.4f} "
          f"test_macro_f1={test['macro_f1']:.4f}", flush=True)


def run_seed_experiments(config, *, seeds=None, num_runs=10, group_id=None, resume=False):
    from .seed_reports import aggregate_seed_group

    seeds = seed_list(config, seeds, num_runs)
    if resume and not group_id:
        raise ValueError("--resume requires --group-id")
    name = config.model_name or config.backbone.split(":")[0].rsplit(".", 1)[-1]
    group_id = group_id or config.experiment_id or (
        "seeds_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8])
    base = replace(config, model_name=name, experiment_id=None)
    base_values = json.loads(json.dumps(base.to_dict()))
    replace(base, experiment_id=group_id)  # validate before creating any directories
    group = (Path(config.output_dir) / name / group_id).resolve()
    manifest_path = group / "manifest.json"
    current_git = git_metadata()
    if resume:
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest["seeds"] != seeds or manifest["base_config"] != base_values:
            raise ValueError("Resume config/seeds differ from the original group")
        if any(manifest.get(key) != current_git.get(key) for key in
               ("git_commit_hash", "git_dirty")):
            raise ValueError("Resume code version differs from the original group")
    else:
        group.mkdir(parents=True, exist_ok=False)
        manifest = {"schema_version": 1, "group_id": group_id, "model_name": name,
                    "seeds": seeds, "base_config": base_values, **current_git,
                    "runs": [{"seed": seed, "directory": f"seed_{seed}", "status": "pending"}
                             for seed in seeds]}
        write_json(group / "base_config.json", base.to_dict())
    manifest["status"] = "running"
    write_manifest(manifest_path, manifest)
    (group / "logs").mkdir(exist_ok=True)
    (group / "worker_configs").mkdir(exist_ok=True)
    print(f"Multi-seed group: {group}; seeds={seeds}", flush=True)
    for index, run in enumerate(manifest["runs"], start=1):
        directory = group / run["directory"]
        if resume and (directory / "completion.json").is_file():
            completion = json.loads((directory / "completion.json").read_text())
            if completion != {"status": "completed", "seed": run["seed"], "experiment_group": group_id}:
                raise ValueError(f"Invalid completion marker: {directory}")
            if not (directory / "summary.json").is_file():
                raise ValueError(f"Completed run has no summary: {directory}")
            run["status"] = "completed"
            print(f"[{index}/{len(seeds)}] seed={run['seed']} already completed", flush=True)
            continue
        if directory.exists():
            # Preserve interrupted attempts; a retry always starts from the pretrained model.
            archive = group / "interrupted_attempts"
            archive.mkdir(exist_ok=True)
            directory.rename(archive / (run["directory"] + "_" + uuid.uuid4().hex[:8]))
        worker_config = replace(base, seed=run["seed"], output_dir=str(group),
                                experiment_id=run["directory"])
        worker_path = group / "worker_configs" / f"{run['directory']}.json"
        write_json(worker_path, worker_config.to_dict())
        run["status"] = "running"
        manifest.pop("error", None)
        write_manifest(manifest_path, manifest)
        log_path = group / "logs" / f"{run['directory']}.log"
        print(f"[{index}/{len(seeds)}] training seed={run['seed']} log={log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                [sys.executable, "-m", "animal_training.multiseed", "--worker-config", str(worker_path),
                 "--group-id", group_id], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            run["status"] = manifest["status"] = "failed"
            manifest["error"] = f"seed={run['seed']} exit_code={result.returncode}; see {log_path}"
            write_manifest(manifest_path, manifest)
            raise ValueError(manifest["error"])
        if not (directory / "completion.json").is_file():
            raise ValueError(f"Worker exited without a completion marker: {directory}")
        run["status"] = "completed"
        write_manifest(manifest_path, manifest)
        result_summary = json.loads((directory / "summary.json").read_text())
        print(f"[{index}/{len(seeds)}] completed seed={run['seed']} "
              f"test_accuracy={result_summary['test_accuracy']:.4f} "
              f"macro_f1={result_summary['test_macro_f1']:.4f}", flush=True)
    manifest["status"] = "aggregating"
    write_manifest(manifest_path, manifest)
    summary = aggregate_seed_group(group)
    manifest["status"] = "completed"
    write_manifest(manifest_path, manifest)
    from .report_bundle import export_report_bundle, report_archive_path
    report = export_report_bundle(group, output_root=config.output_dir)
    print(f"Completed {len(seeds)} seeds. Report: {report / 'report.html'}", flush=True)
    print(f"Report ZIP: {report_archive_path(report)}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Regenerate a multi-seed report from saved runs")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--aggregate", type=Path, help="existing group directory")
    source.add_argument("--worker-config", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--group-id", help=argparse.SUPPRESS)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.worker_config:
        run_worker(args.worker_config, args.group_id)
    else:
        from .seed_reports import aggregate_seed_group
        summary = aggregate_seed_group(args.aggregate, allow_partial=args.allow_partial)
        from .report_bundle import export_report_bundle, report_archive_path
        report = export_report_bundle(args.aggregate)
        print(f"Aggregated {summary['num_runs']}/{summary['expected_runs']} runs: {args.aggregate}")
        print(f"Report folder: {report}")
        print(f"Report ZIP: {report_archive_path(report)}")


if __name__ == "__main__":
    main()
