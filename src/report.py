"""Evaluation report: training setup, quantitative test results and AP / mAP plots.

``python -m src.evaluate`` writes one report per run into ``<run>/evaluation/``:
    report.md                 training setup, test scores, training summary
    average_precision.csv     the scores behind the tables (written by src.metrics)
    average_precision.png     mAP / AP plots overall, per class and per weather
    training_curves.png       training loss and validation mAP per epoch

Compare several runs side by side with:
    python -m src.report runs/<experiment>/<timestamp> runs/<other>/<timestamp> [--output DIR]
"""

import argparse
import csv
import json
from pathlib import Path

from .metrics import COLUMNS
from .utils import PROJECT_ROOT

COLUMN_TITLES = {
    "map50_95": "mAP50-95",
    "map50": "mAP50",
    "map75": "mAP75",
    "recall100": "Recall",
}


# ---------------------------------------------------------------------------
# Reading what training produced
# ---------------------------------------------------------------------------


def load_training_history(run_directory):
    """Per-epoch ``epoch``, ``train_loss``, ``val_map50_95`` and ``val_map50`` for RT-DETR or YOLO runs.

    Returns an empty list when the run has no usable log.
    """
    run_directory = Path(run_directory)
    rtdetr_log = run_directory / "training.csv"
    yolo_log = run_directory / "results.csv"

    history = []
    if rtdetr_log.is_file():
        with rtdetr_log.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                history.append({
                    "epoch": int(float(row["epoch"])),
                    "train_loss": float(row["train_loss"]),
                    "val_map50_95": float(row["val_map50_95"]),
                    "val_map50": float(row["val_map50"]),
                })
    elif yolo_log.is_file():
        with yolo_log.open(encoding="utf-8", newline="") as file:
            for raw in csv.DictReader(file):
                row = {key.strip(): value for key, value in raw.items()}  # Ultralytics pads its headers
                loss_names = ("train/box_loss", "train/cls_loss", "train/dfl_loss")
                history.append({
                    "epoch": int(float(row["epoch"])),
                    "train_loss": sum(float(row[name]) for name in loss_names if name in row),
                    "val_map50_95": float(row["metrics/mAP50-95(B)"]),
                    "val_map50": float(row["metrics/mAP50(B)"]),
                })
    return history


def read_scores(csv_path):
    """Read ``average_precision.csv`` into rows of ``(group, name, images, scores)``; blank cells become -1."""
    rows = []
    with Path(csv_path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            scores = {column: float(row[column]) if row[column] else -1.0 for column in COLUMNS}
            rows.append((row["group"], row["name"], int(row["images"]), scores))
    return rows


def describe_data(dataset_yaml):
    """Image counts and the split recorded by ``python -m src.data`` next to the dataset YAML, if present."""
    info_path = Path(dataset_yaml).parent / "export_info.json"
    if not info_path.is_file():
        return {}
    info = json.loads(info_path.read_text(encoding="utf-8"))
    description = {
        "Train / val / test images": " / ".join(
            f"{info['images'][name]:,}" for name in ("train", "val", "test") if name in info.get("images", {})
        ),
        "Train / val split": f"{info['train_split']:.0%} / {1 - info['train_split']:.0%}",
        "Split seed": info.get("seed"),
    }
    bdd = info.get("bdd100k")
    description["BDD100K added"] = "yes" if bdd else "no (ACDC only)"
    return {key: value for key, value in description.items() if value not in (None, "")}


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def training_setup_rows(configuration, history):
    """Ordered ``(label, value)`` pairs describing how the run was trained."""
    settings = configuration["settings"]
    best = max(history, key=lambda row: row["val_map50_95"]) if history else None

    rows = [
        ("Experiment", configuration["experiment"]),
        ("Model", settings["model"]),
        ("Initial checkpoint", settings.get("checkpoint", "-")),
        ("Dataset YAML", configuration["dataset_yaml"]),
        *describe_data(configuration["dataset_yaml"]).items(),
        ("Image size (long side)", settings["image_size"]),
        ("Batch size / effective batch size", f"{settings['batch_size']} / {settings['effective_batch_size']}"),
        ("Optimizer", f"{settings['optimizer']} (lr {settings['learning_rate']}, weight decay {settings['weight_decay']})"),
        ("Augmentation", "enabled" if settings.get("augmentation") else "disabled"),
        ("Mixed precision", "on" if settings.get("amp") else "off"),
        ("Seed", settings["seed"]),
        ("Epochs (maximum / run)", f"{settings['epochs']} / {len(history) if history else '?'}"),
        ("Early stopping patience", settings.get("patience", "-")),
    ]
    if best:
        rows.append(("Best validation epoch", f"{best['epoch']} (mAP50-95 {best['val_map50_95']:.1%})"))
    rows.append(("Created", configuration.get("created_at", "-")))
    return rows


def markdown_table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in body]
    return "\n".join(lines)


def percent(value):
    return f"{value:.1%}" if value >= 0 else "n/a"


def results_table(rows):
    """Markdown table of the test scores, one row per overall / class / weather group."""
    body = [
        [name if group == "overall" else f"{group}: {name}", f"{images:,}",
         *(percent(scores[column]) for column in COLUMNS)]
        for group, name, images, scores in rows
    ]
    return markdown_table(["Group", "Images", *(COLUMN_TITLES[column] for column in COLUMNS)], body)


def build_report_text(configuration, rows, history):
    overall = next(scores for group, _, _, scores in rows if group == "overall")
    summary = ", ".join(f"{COLUMN_TITLES[column]} {percent(overall[column])}" for column in COLUMNS)
    sections = [
        f"# Evaluation: {configuration['experiment']}",
        f"Test result (overall): {summary}.",
        "## Training setup",
        markdown_table(["Setting", "Value"], [[label, value] for label, value in training_setup_rows(configuration, history)]),
        "## Quantitative results (test split)",
        "mAP50-95 is AP averaged over IoU 0.50 to 0.95 (step 0.05, COCO). mAP50 and mAP75 are AP at one IoU. "
        "Recall is the average recall with up to 100 detections per image. n/a means the group has no images.",
        results_table(rows),
        "## Figures",
        "![AP overview](average_precision.png)",
    ]
    if history:
        sections.append("![Training curves](training_curves.png)")
    return "\n\n".join(sections) + "\n"


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _grouped_bars(axis, labels, series, title):
    """Draw one group of bars per label, one bar per entry in ``series`` (name -> values)."""
    count = len(series)
    width = 0.8 / count
    for offset, (name, values) in enumerate(series.items()):
        positions = [index + (offset - (count - 1) / 2) * width for index in range(len(labels))]
        heights = [max(value, 0.0) for value in values]
        bars = axis.bar(positions, heights, width, label=name)
        for bar, value in zip(bars, values):
            axis.annotate(
                f"{value:.0%}" if value >= 0 else "n/a",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center", va="bottom", fontsize=7,
            )
    axis.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    axis.set(ylim=(0, 1.1), ylabel="AP (0-1)", title=title)
    axis.grid(axis="y", alpha=0.3)
    if count > 1:
        axis.legend(fontsize=8)


def save_average_precision_plot(rows, path, title=None):
    """Bar charts of mAP50-95 / mAP50 / mAP75 / recall overall, and mAP50-95 and mAP50 per class and weather."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    overall = next(scores for group, _, _, scores in rows if group == "overall")
    classes = [(name, scores) for group, name, _, scores in rows if group == "class"]
    weathers = [(name, scores) for group, name, _, scores in rows if group == "weather"]

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5), gridspec_kw={"width_ratios": [1, 2.4, 1.4]})
    _grouped_bars(axes[0], [COLUMN_TITLES[c] for c in COLUMNS], {"overall": [overall[c] for c in COLUMNS]}, "Overall (test)")
    for axis, entries, label in ((axes[1], classes, "Per class"), (axes[2], weathers, "Per weather")):
        _grouped_bars(
            axis, [name for name, _ in entries],
            {
                "mAP50-95": [scores["map50_95"] for _, scores in entries],
                "mAP50": [scores["map50"] for _, scores in entries],
            },
            label,
        )
    if title:
        figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_comparison_plot(named_rows, path):
    """Grouped bars of mAP50-95 for several runs: overall, then each weather condition."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    first = next(iter(named_rows.values()))
    labels = ["overall", *(name for group, name, _, _ in first if group == "weather")]

    series = {}
    for run_name, rows in named_rows.items():
        by_key = {(group, name): scores["map50_95"] for group, name, _, scores in rows}
        series[run_name] = [by_key.get(("overall", "all"), -1.0)] + [
            by_key.get(("weather", label), -1.0) for label in labels[1:]
        ]

    figure, axis = plt.subplots(figsize=(8, 4.5))
    _grouped_bars(axis, labels, series, "Test mAP50-95: overall and per weather")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def save_report(run_directory, configuration, rows):
    """Write report.md and the figures into ``<run_directory>/evaluation``. Returns the report path."""
    from .utils import save_training_plot

    output_directory = Path(run_directory) / "evaluation"
    output_directory.mkdir(parents=True, exist_ok=True)

    history = load_training_history(run_directory)
    save_average_precision_plot(rows, output_directory / "average_precision.png", title=configuration["experiment"])
    if history:
        import matplotlib

        matplotlib.use("Agg")
        save_training_plot(history, output_directory / "training_curves.png")

    report_path = output_directory / "report.md"
    report_path.write_text(build_report_text(configuration, rows, history), encoding="utf-8")
    return report_path


def compare_runs(run_directories, output_directory):
    """Write ``comparison.md`` and ``comparison.png`` for runs that have already been evaluated."""
    named_rows = {}
    for run_directory in run_directories:
        run_directory = Path(run_directory)
        csv_path = run_directory / "evaluation" / "average_precision.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"{csv_path} not found. Run python -m src.evaluate {run_directory} first.")
        configuration = json.loads((run_directory / "configuration.json").read_text(encoding="utf-8"))
        name = configuration["experiment"]
        while name in named_rows:  # the same experiment trained twice
            name += "'"
        named_rows[name] = read_scores(csv_path)

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    labels = [(group, name) for group, name, _, _ in next(iter(named_rows.values()))]
    header = ["Group", *named_rows]
    sections = []
    for column in COLUMNS:
        body = []
        for position, (group, name) in enumerate(labels):
            cells = [percent(rows[position][3][column]) for rows in named_rows.values()]
            body.append([name if group == "overall" else f"{group}: {name}", *cells])
        sections += [f"## {COLUMN_TITLES[column]}", markdown_table(header, body)]
    text = "# Run comparison (test split)\n\n" + "\n\n".join(sections) + "\n\n![mAP50-95](comparison.png)\n"
    (output_directory / "comparison.md").write_text(text, encoding="utf-8")
    save_comparison_plot(named_rows, output_directory / "comparison.png")
    return output_directory / "comparison.md"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories that have been evaluated.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "figures" / "comparison", help="Output folder.")
    arguments = parser.parse_args(argv)

    run_directories = [(PROJECT_ROOT / run).resolve() for run in arguments.runs]
    print(f"Comparison saved to {compare_runs(run_directories, (PROJECT_ROOT / arguments.output).resolve())}")


if __name__ == "__main__":
    main()
