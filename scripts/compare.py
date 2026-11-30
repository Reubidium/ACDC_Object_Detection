"""Compare two or more saved object-detection runs from configs/comparisons.json."""

from pathlib import Path, PureWindowsPath
import sys

# Allow both direct script execution and python -m scripts.<command>.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.terminal_log import print_results, terminal_log

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import math
import os
import textwrap
from src.utils import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "configs" / "comparisons.json"
COMPARISONS_ROOT = PROJECT_ROOT / "comparisons"
WEATHERS = ("fog", "night", "rain", "snow")
LOSS_COMPONENTS = ("box_loss", "cls_loss", "dfl_loss")


@dataclass
class TrainingLog:
    path: Path
    trainer: str
    epochs: list[int]
    metrics: dict[str, list[float]]


@dataclass
class Run:
    label: str
    directory: Path
    evaluation_path: Path
    scores: dict[tuple[str, str], float | None]
    test_images: int | None
    logs: dict[str, TrainingLog]
    latency: dict[str, str] | None = None
    includes_bdd100k: bool = False


def read_run_directories(config_path):
    """Read named run directories relative to the project root."""
    content = config_path.read_text(encoding="utf-8-sig")
    config = json.loads(content) if content.strip() else {}
    runs = config.get("runs") if isinstance(config, dict) else None
    if not isinstance(runs, dict) or len(runs) < 2:
        raise ValueError(f'{config_path} must list at least two run directories under "runs".')

    directories = {}
    for label, value in runs.items():
        if not label.strip() or not isinstance(value, str) or not value.strip():
            raise ValueError("Each run needs a nonempty label and relative directory path.")
        path = PureWindowsPath(value)
        if Path(value).is_absolute() or path.anchor:
            raise ValueError(f"Use a project-relative path for {label!r}: {value}")
        directory = (PROJECT_ROOT / path.as_posix()).resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"Run directory for {label!r} not found: {directory}")
        if directory in directories.values():
            raise ValueError(f"Run directory listed more than once: {directory}")
        directories[label] = directory
    return directories


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames:
            reader.fieldnames = [field.strip() for field in reader.fieldnames]
        return list(reader)


def read_evaluation(path):
    """Read overall, weather, and class AP50–90 from the held-out evaluation."""
    if not path.is_file():
        return {}, None

    scores = {}
    test_images = None
    for row in read_csv(path):
        if not {"group", "name", "images", "ap50_90"} <= row.keys():
            raise ValueError(f"Expected AP50–90 columns in {path}.")
        key = (row["group"].strip(), row["name"].strip())
        value = row["ap50_90"].strip()
        scores[key] = float(value) if value else None
        if key == ("overall", "all"):
            test_images = int(row["images"])
    return scores, test_images


def optional_number(row, key):
    value = row.get(key)
    return float(value) if value and value.strip() else math.nan


def yolo_loss(row, split):
    """Sum the weighted box, class, and DFL components already logged by YOLO."""
    return sum(optional_number(row, f"{split}/{component}") for component in LOSS_COMPONENTS)


def read_training_log(directory):
    """Read one stage's YOLO or RT-DETR epoch log."""
    yolo_path = directory / "results.csv"
    rtdetr_path = directory / "training.csv"
    if yolo_path.is_file():
        path, trainer = yolo_path, "YOLO"
    elif rtdetr_path.is_file():
        path, trainer = rtdetr_path, "RT-DETR"
    else:
        return None

    epochs = []
    metrics = {
        "training_map50_95": [],
        "training_loss": [],
        "validation_map50_95": [],
        "validation_loss": [],
    }
    for row in read_csv(path):
        epochs.append(int(row["epoch"]))
        metrics["training_map50_95"].append(optional_number(row, "train_map50_95"))
        if trainer == "YOLO":
            metrics["validation_map50_95"].append(optional_number(row, "metrics/mAP50-95(B)"))
            metrics["training_loss"].append(yolo_loss(row, "train"))
            metrics["validation_loss"].append(yolo_loss(row, "val"))
        else:
            metrics["validation_map50_95"].append(optional_number(row, "val_map50_95"))
            metrics["training_loss"].append(optional_number(row, "train_loss"))
            metrics["validation_loss"].append(optional_number(row, "val_loss"))
    return TrainingLog(path, trainer, epochs, metrics)


def load_run(label, directory):
    evaluation_path = directory / "evaluation" / "average_precision.csv"
    scores, test_images = read_evaluation(evaluation_path)
    logs = {}
    for stage, folder in (("ACDC", directory), ("BDD100K", directory / "bdd100k_pretraining")):
        log = read_training_log(folder)
        if log is not None:
            logs[stage] = log
    path = evaluation_path.parent / "latency.csv"
    latency = read_csv(path)[0] if path.is_file() else None
    configuration_path = directory / "configuration.json"
    settings = json.loads(configuration_path.read_text(encoding="utf-8-sig")).get("settings", {}) if configuration_path.is_file() else {}
    acdc_only = settings.get("ACDC_dataset_only")
    includes_bdd100k = not acdc_only if isinstance(acdc_only, bool) else "BDD100K" in logs
    return Run(label, directory, evaluation_path, scores, test_images, logs, latency, includes_bdd100k)


def ap_percent(score):
    return "" if score is None else f"{100 * score:.2f}"


def write_detection_table(runs, output_directory):
    """Write held-out ACDC scores as percentages."""
    path = output_directory / "final_detection_performance.csv"
    groups = [("overall", "all")] + [("weather", weather) for weather in WEATHERS]
    headers = ["Run", "Test images", "Overall mAP50–90 (%)"]
    headers.extend(f"{weather.title()} mAP50–90 (%)" for weather in WEATHERS)
    headers.extend(["Mean latency (ms/image)", "Median latency (ms/image)", "P95 latency (ms/image)"])
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        for run in runs:
            row = [run.label, run.test_images]
            row.extend(ap_percent(run.scores.get(group)) for group in groups)
            row.extend((run.latency or {}).get(key, "") for key in ("mean_ms", "median_ms", "p95_ms"))
            writer.writerow(row)
            score = row[2]
            print(f"  {run.label}: {score + '%' if score else 'overall test score unavailable'}")
    image_counts = {run.test_images for run in runs if run.test_images is not None}
    if len(image_counts) > 1:
        print("Warning: the evaluations report different numbers of test images.")


def plot_accuracy_latency(plt, runs, colors, directory):
    measured = [run for run in runs if run.latency and run.scores.get(("overall", "all")) is not None]
    if not measured:
        return
    fig, ax = plt.subplots(layout="constrained")
    for run in measured:
        ax.scatter(float(run.latency["mean_ms"]), 100 * run.scores[("overall", "all")],
                   color=colors[run.label], label=run.label)
    ax.set(xlabel="Mean end-to-end latency (ms/image)", ylabel="Held-out mAP50–90 (%)")
    ax.legend()
    fig.savefig(directory / "accuracy_latency.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_overall_map(plt, runs, colors, output_directory):
    runs = sorted(runs, key=lambda run: run.scores.get(("overall", "all"))
                  if run.scores.get(("overall", "all")) is not None else math.inf)
    fig, ax = plt.subplots(figsize=(max(7, 1.65 * len(runs)), 6), layout="constrained")
    scores = [run.scores.get(("overall", "all")) for run in runs]
    peak = max((100 * score for score in scores if score is not None), default=0)
    ax.set_ylim(0, max(10, peak * 1.18))
    ax.set_xlim(-0.5, len(runs) - 0.5)
    ax.set(title="Held-out ACDC overall mAP50–90", ylabel="mAP (%)", xticks=[])
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for index, (run, score) in enumerate(zip(runs, scores)):
        label = textwrap.fill(run.label, width=16)
        if score is None:
            ax.annotate(f"{label}\nUnavailable", (index, 0), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9)
            continue
        height = 100 * score
        red, green, blue = colors[run.label][:3]
        ink = "black" if 0.299 * red + 0.587 * green + 0.114 * blue > 0.5 else "white"
        bars = ax.bar(index, height, width=0.92, color=colors[run.label])
        if height >= ax.get_ylim()[1] * 0.16:
            ax.text(index, height / 2, label, ha="center", va="center", fontsize=9, color=ink)
            caption = f"{height:.2f}%"
        else:
            caption = f"{height:.2f}%\n{label}"
        ax.bar_label(bars, labels=[caption], padding=4)
    fig.savefig(output_directory / "overall_map50_90.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_grouped_scores(plt, runs, colors, output_directory, group, names, title, ylabel, filename):
    """Plot each run at the same offset within every score group."""
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    width = 0.8 / len(runs)
    for index, run in enumerate(runs):
        offset = (index - (len(runs) - 1) / 2) * width
        positions, heights = [], []
        for class_index, name in enumerate(names):
            value = run.scores.get((group, name))
            if value is not None:
                positions.append(class_index + offset)
                heights.append(100 * value)
        if positions:
            ax.bar(positions, heights, width, label=run.label, color=colors[run.label])
        else:
            ax.bar([], [], width, label=f"{run.label} (unavailable)", color=colors[run.label])
    if not any(run.scores.get((group, name)) is not None for run in runs for name in names):
        ax.text(0.5, 0.5, "Scores unavailable. Run evaluate.py for these runs.",
                transform=ax.transAxes, ha="center")
    ax.set_xticks(range(len(names)), names, rotation=25, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=min(2, len(runs)))
    fig.savefig(output_directory / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_history(plt, runs, colors, stage, metric, title, output_directory):
    """Plot the available series and identify unlogged metrics in the legend."""
    if metric == "training_map50_95" and not any(
        math.isfinite(value)
        for run in runs if stage in run.logs
        for value in run.logs[stage].metrics[metric]
    ):
        return

    is_loss = metric.endswith("_loss")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.set_title(f"{stage} {title}")
    has_data = False
    for run in runs:
        log = run.logs.get(stage)
        values = log.metrics[metric] if log else []
        if any(math.isfinite(value) for value in values):
            has_data = True
            scale = 1 if is_loss else 100
            ax.plot(log.epochs, [value * scale for value in values],
                    color=colors[run.label], label=run.label, marker=".", markersize=3)
        else:
            ax.plot([], [], color=colors[run.label], label=f"{run.label} (not logged)")
    if not has_data:
        ax.text(0.5, 0.5, "No values logged for this metric",
                transform=ax.transAxes, ha="center")
    ax.set_ylabel("Loss" if is_loss else "mAP50–95 (%)")
    ax.set_xlabel("Epoch")
    ax.xaxis.get_major_locator().set_params(integer=True, min_n_ticks=1)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=min(2, len(runs)))
    fig.savefig(output_directory / f"{stage.lower()}_{metric}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def relative_path(path):
    return Path(os.path.relpath(path, PROJECT_ROOT)).as_posix()


def write_manifest(output_directory, config_path, timestamp, runs):
    records = []
    for run in runs:
        configuration_path = run.directory / "configuration.json"
        records.append({
            "label": run.label,
            "directory": relative_path(run.directory),
            "run_configuration": relative_path(configuration_path) if configuration_path.is_file() else None,
            "evaluation_csv": relative_path(run.evaluation_path) if run.evaluation_path.is_file() else None,
            "training_logs": {stage: relative_path(log.path) for stage, log in run.logs.items()},
        })

    manifest = {"created_at": timestamp.isoformat(), "config": relative_path(config_path), "runs": records}
    path = output_directory / "comparison_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH,
                        help="Comparison JSON path (default: configs/comparisons.json).")
    args = parser.parse_args(argv)
    config_path = (PROJECT_ROOT / args.config).resolve()
    timestamp = datetime.now().astimezone()
    output_directory = COMPARISONS_ROOT / f"comparison_{timestamp:%Y-%m-%d_%H-%M-%S_%f}"
    output_directory.mkdir(parents=True)
    with terminal_log(output_directory / "comparison.txt"):
        print(f"Comparison configuration: {config_path}")
        generate_comparison(parser, config_path, output_directory, timestamp)


def generate_comparison(parser, config_path, output_directory, timestamp):
    try:
        directories = read_run_directories(config_path)
        runs = [load_run(label, directory) for label, directory in directories.items()]
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    palette = plt.get_cmap("tab20").colors
    colors = {run.label: palette[index % len(palette)] for index, run in enumerate(runs)}

    for run in runs:
        print(f"{run.label}: {run.directory}")
    print("Held-out ACDC mAP50–90")
    write_detection_table(runs, output_directory)
    classes = list(dict.fromkeys(name for run in runs for group, name in run.scores if group == "class"))
    with (output_directory / "per_class_ap50_90.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Run", *(f"{name} AP50–90 (%)" for name in classes)])
        for run in runs:
            writer.writerow([run.label, *(ap_percent(run.scores.get(("class", name))) for name in classes)])

    plot_grouped_scores(plt, runs, colors, output_directory, "class", classes,
                        "Held-out ACDC per-class AP50–90", "AP (%)", "per_class_ap50_90.png")
    plot_overall_map(plt, runs, colors, output_directory)
    plot_grouped_scores(plt, runs, colors, output_directory, "weather", WEATHERS,
                        "Held-out ACDC mAP50–90 by weather", "mAP (%)", "per_weather_map50_90.png")
    plot_accuracy_latency(plt, runs, colors, output_directory)

    stage_runs = {"ACDC": runs, "BDD100K": [run for run in runs if run.includes_bdd100k]}
    for stage, selected_runs in stage_runs.items():
        if not selected_runs:
            continue
        for metric, title in (
            ("training_map50_95", "training mAP50–95"),
            ("training_loss", "training loss"),
            ("validation_map50_95", "validation mAP50–95"),
            ("validation_loss", "validation loss"),
        ):
            plot_history(plt, selected_runs, colors, stage, metric, title, output_directory)

    write_manifest(output_directory, config_path, timestamp, runs)
    print_results(output_directory / "final_detection_performance.csv")
    print_results(output_directory / "per_class_ap50_90.csv")
    print(f"Comparison saved to {output_directory}")


if __name__ == "__main__":
    main()
