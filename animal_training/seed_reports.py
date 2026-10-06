"""Aggregate compatible seed runs without loading a model or a checkpoint."""

import csv
import html
import json
import math
from pathlib import Path
import shutil

import numpy as np

from .reporting import EPOCH_FIELDS, write_csv


STAT_METRICS = (
    "val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1", "test_weighted_f1",
    "best_epoch", "total_training_time_sec", "average_epoch_time_sec", "inference_time_per_image",
    "images_per_second", "peak_gpu_memory_mb", "checkpoint_size_mb",
)
SEED_FIELDS = (
    "seed", "experiment_id", "best_epoch", "val_accuracy", "val_macro_f1", "test_accuracy",
    "test_macro_f1", "test_weighted_f1", "total_training_time_sec", "average_epoch_time_sec",
    "total_parameters", "trainable_parameters", "feature_dim", "inference_time_per_image",
    "images_per_second", "peak_gpu_memory_mb", "checkpoint_size_mb", "git_branch", "git_commit_hash",
)
GROUP_LIGHTWEIGHT_FILES = (
    "multi_seed_summary.json", "base_config.json", "manifest.json", "seed_results.csv",
    "metrics_aggregate.csv", "class_metrics_aggregate.csv", "misclassification_frequency.csv",
    "confusion_matrix_mean.csv", "confusion_matrix_std.csv",
)


def statistics(values):
    available = [float(value) for value in values if value is not None]
    if any(not math.isfinite(value) for value in available):
        raise ValueError("Cannot aggregate non-finite metrics")
    if not available:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    return {"mean": float(np.mean(available)),
            "std": float(np.std(available, ddof=1)) if len(available) > 1 else None,
            "min": min(available), "max": max(available), "n": len(available)}


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def aggregate_seed_group(group, *, allow_partial=False):
    from .trainer import write_json

    group = Path(group)
    manifest = read_json(group / "manifest.json")
    expected = manifest["seeds"]
    completed = [run for run in manifest["runs"] if run["status"] == "completed"]
    if not completed:
        raise ValueError("No completed seeds to aggregate")
    if len(completed) != len(expected) and not allow_partial:
        raise ValueError("Group is incomplete; use --allow-partial for a clearly labeled partial report")
    runs = []
    for run in completed:
        directory = group / run["directory"]
        completion = read_json(directory / "completion.json")
        summary = read_json(directory / "summary.json")
        config = read_json(directory / "config.json")
        test = read_json(directory / "test_metrics.json")
        if summary["seed"] != run["seed"] or completion.get("seed") != run["seed"]:
            raise ValueError(f"Seed metadata mismatch: {directory}")
        if summary.get("experiment_group") != manifest["group_id"]:
            raise ValueError(f"Experiment group mismatch: {directory}")
        comparable = {key: value for key, value in config.items()
                      if key not in {"seed", "output_dir", "experiment_id", "experiment_metadata"}}
        metadata = config["experiment_metadata"]
        signature = {
            "config": comparable, "dataset_splits": metadata["dataset_splits"],
            "environment": metadata["environment"],
            "git_commit_hash": summary["git_commit_hash"], "git_dirty": summary["git_dirty"],
            "class_order": test["class_order"],
            **{key: summary[key] for key in ("feature_dim", "total_parameters", "trainable_parameters")},
        }
        if runs and signature != runs[0]["signature"]:
            raise ValueError(f"Cannot mix different settings, splits, preprocessing, environments or code: {directory}")
        metrics = read_csv(directory / "metrics.csv")
        if len(metrics) != config["epochs"] or [int(row["epoch"]) for row in metrics] != list(range(1, config["epochs"] + 1)):
            raise ValueError(f"Incomplete epoch history: {directory}")
        predictions = read_csv(directory / "predictions.csv")
        if len(predictions) != test["num_samples"]:
            raise ValueError(f"Incomplete test predictions: {directory}")
        runs.append({**run, "summary": summary, "config": config, "test": test,
                     "signature": signature, "metrics": metrics, "predictions": predictions})
    actual_seeds = [run["seed"] for run in runs]
    if len(set(actual_seeds)) != len(actual_seeds) or any(seed not in expected for seed in actual_seeds):
        raise ValueError("Duplicate or unexpected seeds")
    classes = runs[0]["test"]["class_order"]
    stats = {metric: statistics([run["summary"].get(metric) for run in runs]) for metric in STAT_METRICS}
    summary = {
        "schema_version": 1, "model_name": manifest["model_name"], "group_id": manifest["group_id"],
        "status": "completed" if len(runs) == len(expected) else "partial",
        "num_runs": len(runs), "expected_runs": len(expected), "seeds": actual_seeds,
        "expected_seeds": expected, "statistics": stats, "std_method": "sample standard deviation (ddof=1)",
        "metric_scale": "accuracy and F1 in [0,1]; seconds; memory/checkpoint sizes in MiB",
        "feature_dim": runs[0]["summary"]["feature_dim"],
        "fine_tuning_mode": runs[0]["summary"]["fine_tuning_mode"],
        "total_parameters": runs[0]["summary"]["total_parameters"],
        "trainable_parameters": runs[0]["summary"]["trainable_parameters"],
        "total_group_training_time_sec": sum(run["summary"]["total_training_time_sec"] for run in runs),
        "git_branch": runs[0]["summary"]["git_branch"],
        "git_commit_hash": runs[0]["summary"]["git_commit_hash"],
        "git_dirty": runs[0]["summary"]["git_dirty"],
        "base_config": manifest["base_config"], "dataset_splits": runs[0]["signature"]["dataset_splits"],
        "preprocessing": runs[0]["config"]["preprocessing"],
        "environment": runs[0]["signature"]["environment"],
        "runs": [{"seed": run["seed"], "directory": run["directory"],
                  "best_epoch": run["summary"]["best_epoch"]} for run in runs],
        "model_selection": "validation macro F1 by default, independently per seed; no best seed selected on test",
    }
    write_csv(group / "seed_results.csv", SEED_FIELDS,
              [{key: run["summary"].get(key) for key in SEED_FIELDS} for run in runs])
    epoch_rows = []
    for index in range(len(runs[0]["metrics"])):
        row = {"epoch": index + 1}
        for metric in EPOCH_FIELDS[1:]:
            result = statistics([float(run["metrics"][index][metric])
                                 if run["metrics"][index][metric] else None for run in runs])
            row.update({f"{metric}_{key}": result[key] for key in ("mean", "std", "n")})
        epoch_rows.append(row)
    write_csv(group / "metrics_aggregate.csv", tuple(epoch_rows[0]), epoch_rows)
    class_rows = []
    for name in classes:
        row = {"class": name, "num_runs": len(runs)}
        for metric in ("precision", "recall", "f1", "support"):
            result = statistics([run["test"]["class_wise"][name][metric] for run in runs])
            row.update({f"{metric}_{key}": result[key] for key in ("mean", "std")})
        class_rows.append(row)
    write_csv(group / "class_metrics_aggregate.csv", tuple(class_rows[0]), class_rows)
    matrices = np.array([run["test"]["confusion_matrix"] for run in runs], dtype=float)
    mean_matrix = matrices.mean(axis=0)
    std_matrix = matrices.std(axis=0, ddof=1) if len(runs) > 1 else None
    for label, matrix in (("mean", mean_matrix), ("std", std_matrix)):
        write_csv(group / f"confusion_matrix_{label}.csv", ("ground_truth", *classes),
                  [{"ground_truth": name, **{prediction: float(matrix[i, j]) if matrix is not None else None
                                             for j, prediction in enumerate(classes)}}
                   for i, name in enumerate(classes)])
    errors = []
    for index, first in enumerate(runs[0]["predictions"]):
        observations = [run["predictions"][index] for run in runs]
        if any((row["sample_index"], row["filename"], row["ground_truth"]) !=
               (first["sample_index"], first["filename"], first["ground_truth"]) for row in observations):
            raise ValueError("Test prediction membership/order differs across seeds")
        count = sum(row["prediction"] != row["ground_truth"] for row in observations)
        predictions = [row["prediction"] for row in observations]
        errors.append({
            "sample_index": int(first["sample_index"]), "filename": first["filename"],
            "ground_truth": first["ground_truth"], "num_runs": len(runs), "error_count": count,
            "error_rate": count / len(runs),
            "most_frequent_prediction": max(classes, key=predictions.count),
            "mean_prediction_confidence": float(np.mean([float(row["prediction_confidence"]) for row in observations])),
            "mean_ground_truth_probability": float(np.mean([
                float(row[f"probability_{first['ground_truth']}"]) for row in observations])),
        })
    errors.sort(key=lambda row: (-row["error_count"], row["sample_index"]))
    write_csv(group / "misclassification_frequency.csv", tuple(errors[0]), errors)
    summary["class_metrics"] = class_rows
    plot_reports(group, summary, runs, epoch_rows, class_rows, mean_matrix)
    shutil.copy2(group / runs[0]["directory"] / "class_distribution.png", group / "class_distribution.png")
    write_html(group, summary, runs, class_rows)
    write_json(group / "multi_seed_summary.json", summary)
    return summary


def plot_reports(group, summary, runs, epochs, class_rows, matrix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    def save(figure, filename):
        figure.tight_layout()
        figure.savefig(group / filename, dpi=180, bbox_inches="tight")
        plt.close(figure)

    label = f"{summary['model_name']} ({summary['num_runs']}/{summary['expected_runs']} seeds)"
    x = np.arange(len(runs))
    seeds = [run["seed"] for run in runs]
    figure, axes = plt.subplots(1, 3, figsize=(17, 5))
    for axis, metric, title in zip(axes, ("test_accuracy", "test_macro_f1", "test_weighted_f1"),
                                   ("Test Accuracy", "Test Macro F1", "Test Weighted F1")):
        values = [run["summary"][metric] for run in runs]
        result = summary["statistics"][metric]
        axis.plot(x, values, marker="o", label="Per seed")
        axis.axhline(result["mean"], color="tab:orange", linestyle="--", label="Mean")
        if result["std"] is not None:
            axis.axhspan(max(0, result["mean"] - result["std"]), min(1, result["mean"] + result["std"]),
                         color="tab:orange", alpha=0.15, label="Mean ± 1 SD")
        axis.set(title=title, xlabel="Seed", ylabel=title, xticks=x, xticklabels=seeds,
                 ylim=(max(0, min(values) - 0.05), min(1, max(values) + 0.05)))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(fontsize=8)
        axis.grid(alpha=0.2)
    figure.suptitle(label)
    save(figure, "seed_performance.png")

    figure, axis = plt.subplots(figsize=(9, 5))
    metrics = ("test_accuracy", "test_macro_f1", "test_weighted_f1")
    values = [[run["summary"][metric] for run in runs] for metric in metrics]
    axis.boxplot(values, tick_labels=["Accuracy", "Macro F1", "Weighted F1"])
    for index, observations in enumerate(values, 1):
        axis.scatter(index + np.linspace(-0.08, 0.08, len(observations)), observations, alpha=0.7)
    axis.set(title=f"{label} — Test Performance Distribution", ylabel="Score")
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    save(figure, "performance_distribution.png")

    figure, axes = plt.subplots(1, 3, figsize=(17, 5))
    epoch_x = [row["epoch"] for row in epochs]
    for axis, metrics, title in (
        (axes[0], ("train_loss", "val_loss"), "Loss"),
        (axes[1], ("train_accuracy", "val_accuracy"), "Accuracy"),
        (axes[2], ("val_macro_f1",), "Validation Macro F1"),
    ):
        for metric in metrics:
            mean = np.array([row[f"{metric}_mean"] for row in epochs])
            deviation = np.array([row[f"{metric}_std"] or 0 for row in epochs])
            axis.plot(epoch_x, mean, marker="o", markersize=3, label=metric.replace("_", " ").title())
            axis.fill_between(epoch_x, np.maximum(0, mean - deviation),
                              mean + deviation if title == "Loss" else np.minimum(1, mean + deviation), alpha=0.15)
        axis.set(title=f"{title} (mean ± 1 SD)", xlabel="Epoch", ylabel=title)
        axis.grid(alpha=0.2)
        axis.legend()
    figure.suptitle(label)
    save(figure, "learning_curves_aggregate.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    classes = [row["class"] for row in class_rows]
    axis.bar(classes, [row["f1_mean"] for row in class_rows],
             yerr=[row["f1_std"] or 0 for row in class_rows], capsize=4, label="Mean ± 1 SD")
    axis.set(title=f"{label} — Test Class-wise F1", xlabel="Class", ylabel="F1", ylim=(0, 1))
    axis.tick_params(axis="x", rotation=35)
    axis.legend()
    save(figure, "class_f1_aggregate.png")
    normalized = np.divide(matrix, matrix.sum(axis=1, keepdims=True), out=np.zeros_like(matrix),
                           where=matrix.sum(axis=1, keepdims=True) != 0)
    for values, filename, title, percentage in (
        (matrix, "confusion_matrix_mean.png", "Mean Test Confusion Matrix", False),
        (normalized, "confusion_matrix_normalized.png", "Mean Test Confusion Matrix (row normalized)", True),
    ):
        figure, axis = plt.subplots(figsize=(10, 9))
        heatmap = axis.imshow(values, cmap="Blues", vmin=0, vmax=1 if percentage else None)
        figure.colorbar(heatmap, ax=axis, label="Fraction" if percentage else "Mean image count")
        axis.set(title=f"{label}\n{title}", xlabel="Predicted class", ylabel="Ground truth class",
                 xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes, yticklabels=classes)
        plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
        for i in range(len(classes)):
            for j in range(len(classes)):
                value = values[i, j]
                axis.text(j, i, f"{value:.1%}" if percentage else f"{value:.1f}", ha="center", va="center",
                          color="white" if value > values.max() / 2 else "black", fontsize=9)
        save(figure, filename)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, metric, title in zip(axes, ("total_training_time_sec", "inference_time_per_image"),
                                   ("Training Time (seconds)", "Forward Time per Image (milliseconds)")):
        scale = 1000 if metric == "inference_time_per_image" else 1
        axis.bar(x, [run["summary"][metric] * scale for run in runs])
        axis.set(title=title, xlabel="Seed", ylabel=title, xticks=x, xticklabels=seeds)
    figure.suptitle(label)
    save(figure, "efficiency.png")


def write_html(group, summary, runs, class_rows):
    def score(metric):
        result = summary["statistics"][metric]
        deviation = f" ± {result['std']:.2%}" if result["std"] is not None else " (SD unavailable)"
        return f"{result['mean']:.2%}{deviation}"

    title = html.escape(summary["model_name"])
    seed_rows = "".join(
        f"<tr><td><a href='{html.escape(run['directory'], quote=True)}/summary.json'>{run['seed']}</a></td>"
        f"<td>{run['summary']['best_epoch']}</td><td>{run['summary']['test_accuracy']:.2%}</td>"
        f"<td>{run['summary']['test_macro_f1']:.2%}</td><td>{run['summary']['test_weighted_f1']:.2%}</td>"
        f"<td>{run['summary']['total_training_time_sec']:.2f}</td></tr>" for run in runs)
    classes = "".join(f"<tr><td>{html.escape(row['class'])}</td>" + "".join(
        f"<td>{row[f'{metric}_mean']:.2%} ± {row[f'{metric}_std']:.2%}</td>"
        if row[f"{metric}_std"] is not None else f"<td>{row[f'{metric}_mean']:.2%}</td>"
        for metric in ("precision", "recall", "f1")) + f"<td>{row['support_mean']:.0f}</td></tr>" for row in class_rows)
    figures = "".join(f"<img src='{name}' alt='{html.escape(caption)}' loading='lazy'>" for name, caption in (
        ("seed_performance.png", "Seed별 test 성능"), ("performance_distribution.png", "성능 분포"),
        ("learning_curves_aggregate.png", "평균 학습 곡선"), ("class_f1_aggregate.png", "Class별 평균 F1"),
        ("confusion_matrix_mean.png", "평균 confusion matrix"),
        ("confusion_matrix_normalized.png", "정규화 confusion matrix"),
        ("class_distribution.png", "Dataset class distribution"), ("efficiency.png", "효율성")))
    config = summary["base_config"]
    content = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>{title} seed 실험 결과</title>
<style>body{{font:16px system-ui;margin:32px auto;max-width:1200px;padding:0 20px;color:#172b4d;background:#f7f9fc}}
table{{border-collapse:collapse;width:100%;background:white;margin:16px 0}}th,td{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}
.cards{{display:flex;gap:16px;flex-wrap:wrap}}.card{{background:white;padding:20px;border-radius:12px;flex:1}}
.score{{font-size:24px;font-weight:bold}}img{{max-width:100%;background:white;margin:16px 0}}a{{color:#1459ab}}</style>
<h1>{title} — {summary['num_runs']}/{summary['expected_runs']} seed 실험 결과</h1>
<p>상태: {summary['status']} · Seeds: {', '.join(map(str, summary['seeds']))}</p>
<p>입력 {summary['preprocessing']['input_size']} · {html.escape(summary['fine_tuning_mode'])} training ·
Optimizer: {html.escape(config['optimizer'])} · LR {config['learning_rate']} ·
Batch {config['batch_size']} · Epochs {config['epochs']} · Feature dim {summary['feature_dim']}</p>
<p>모든 seed의 결과를 동일하게 반영합니다. 각 실행의 checkpoint는 validation으로 선택하고 test는 최종 평가에 사용합니다.
±는 seed 간 표본 표준편차(ddof=1)이며 test 데이터 자체에 대한 신뢰구간을 의미하지 않습니다.</p>
<div class="cards"><div class="card">Test Accuracy<div class="score">{score('test_accuracy')}</div></div>
<div class="card">Test Macro F1<div class="score">{score('test_macro_f1')}</div></div>
<div class="card">Test Weighted F1<div class="score">{score('test_weighted_f1')}</div></div></div>
<h2>Seed별 결과</h2><table><thead><tr><th>Seed</th><th>Best epoch</th><th>Accuracy</th><th>Macro F1</th><th>Weighted F1</th><th>Training time (sec)</th></tr></thead>
<tbody>{seed_rows}</tbody></table><h2>Class별 평균 ± 표준편차</h2>
<table><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support/run</th></tr></thead><tbody>{classes}</tbody></table>
<p><a href="multi_seed_summary.json">통합 JSON</a> · <a href="seed_results.csv">Seed별 CSV</a> ·
<a href="metrics_aggregate.csv">Epoch 평균/표준편차 CSV</a> · <a href="class_metrics_aggregate.csv">Class별 CSV</a> ·
<a href="misclassification_frequency.csv">이미지별 오분류 빈도</a> · <a href="manifest.json">실행 상태</a></p>
{figures}<p>Git: {html.escape(str(summary['git_branch']))} / {html.escape(str(summary['git_commit_hash']))}</p></html>"""
    (group / "report.html").write_text(content, encoding="utf-8")
