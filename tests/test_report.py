"""Tests for the evaluation report (setup table, results table, plots, run comparison)."""

import csv
import json

import pytest

pytest.importorskip("matplotlib")

from src.metrics import COLUMNS, save_average_precision
from src.report import (
    compare_runs,
    load_training_history,
    read_scores,
    results_table,
    save_report,
)


def make_rows(scale=1.0):
    def scores(base):
        return {
            "map50_95": base * 0.5 * scale, "map50": base * 0.8 * scale,
            "map75": base * 0.55 * scale, "recall100": base * 0.6 * scale,
        }

    rows = [("overall", "all", 406, scores(1.0))]
    rows += [("class", name, 100, scores(0.9)) for name in ("person", "car")]
    rows += [("weather", name, 100, scores(1.0)) for name in ("fog", "night", "rain")]
    rows.append(("weather", "snow", 0, dict.fromkeys(COLUMNS, -1.0)))
    return rows


def make_run(tmp_path, name, model="rtdetr", scale=1.0):
    run = tmp_path / name
    run.mkdir()
    settings = {
        "model": model, "checkpoint": "weights.pt", "image_size": 960, "batch_size": 1,
        "effective_batch_size": 16, "optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": 5e-4,
        "augmentation": False, "amp": True, "seed": 8, "epochs": 100, "patience": 20,
    }
    configuration = {
        "experiment": name, "created_at": "2026-11-14T10:00:00", "dataset_yaml": str(tmp_path / "ACDC.yaml"),
        "settings": settings,
    }
    (run / "configuration.json").write_text(json.dumps(configuration), encoding="utf-8")
    (tmp_path / "export_info.json").write_text(json.dumps({
        "seed": 8, "train_split": 0.8, "images": {"train": 80, "val": 20, "test": 10}, "bdd100k": {"root": "x"},
    }), encoding="utf-8")
    return run, configuration


def test_rtdetr_history_is_read(tmp_path):
    run, _ = make_run(tmp_path, "rtdetr")
    (run / "training.csv").write_text(
        "epoch,train_loss,val_map50_95,val_map50,learning_rate,epoch_seconds\n"
        "1,5.0,0.10,0.20,0.0001,10\n2,4.0,0.15,0.30,0.0001,10\n", encoding="utf-8")
    history = load_training_history(run)
    assert [row["epoch"] for row in history] == [1, 2]
    assert history[1]["val_map50_95"] == pytest.approx(0.15)


def test_yolo_history_is_read_with_padded_headers(tmp_path):
    run, _ = make_run(tmp_path, "yolo", model="yolo")
    header = ["epoch", "train/box_loss", "train/cls_loss", "train/dfl_loss", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]
    with (run / "results.csv").open("w", encoding="utf-8", newline="") as file:
        file.write(",".join(f"{name:>20}" for name in header) + "\n")
        file.write("1,1.0,2.0,3.0,0.4,0.2\n")
    history = load_training_history(run)
    assert history == [{"epoch": 1, "train_loss": 6.0, "val_map50_95": 0.2, "val_map50": 0.4}]


def test_run_without_logs_has_no_history(tmp_path):
    run, _ = make_run(tmp_path, "empty")
    assert load_training_history(run) == []


def test_results_table_formats_percentages_and_missing_groups():
    table = results_table(make_rows())
    assert table.splitlines()[0] == "| Group | Images | mAP50-95 | mAP50 | mAP75 | Recall |"
    assert "| all | 406 | 50.0% | 80.0% | 55.0% | 60.0% |" in table
    assert "| weather: snow | 0 | n/a | n/a | n/a | n/a |" in table


def test_save_report_writes_text_and_figures(tmp_path):
    run, configuration = make_run(tmp_path, "rtdetr")
    (run / "training.csv").write_text(
        "epoch,train_loss,val_map50_95,val_map50,learning_rate,epoch_seconds\n"
        "1,5.0,0.10,0.20,0.0001,10\n2,4.0,0.30,0.40,0.0001,10\n", encoding="utf-8")

    report = save_report(run, configuration, make_rows())
    text = report.read_text(encoding="utf-8")

    assert "## Training setup" in text and "## Quantitative results (test split)" in text
    assert "Train / val / test images | 80 / 20 / 10" in text
    assert "Train / val split | 80% / 20%" in text
    assert "Best validation epoch | 2 (mAP50-95 30.0%)" in text
    assert "Epochs (maximum / run) | 100 / 2" in text
    for figure in ("average_precision.png", "training_curves.png"):
        assert (run / "evaluation" / figure).stat().st_size > 1000


def test_report_without_training_log_still_works(tmp_path):
    run, configuration = make_run(tmp_path, "rtdetr")
    report = save_report(run, configuration, make_rows())
    assert not (run / "evaluation" / "training_curves.png").exists()
    assert "training_curves" not in report.read_text(encoding="utf-8")


def test_scores_round_trip_through_csv(tmp_path):
    rows = make_rows()
    path = save_average_precision(rows, tmp_path)
    restored = read_scores(path)
    assert [row[:3] for row in restored] == [row[:3] for row in rows]
    assert restored[0][3]["map50_95"] == pytest.approx(0.5)
    assert restored[-1][3]["map50"] == -1.0


def test_compare_runs_builds_table_and_plot(tmp_path):
    runs = []
    for name, scale in (("ia_yolo", 1.0), ("rtdetr", 0.8)):
        run, _ = make_run(tmp_path, name, scale=scale)
        save_average_precision(make_rows(scale), run / "evaluation")
        runs.append(run)

    comparison = compare_runs(runs, tmp_path / "out")
    text = comparison.read_text(encoding="utf-8")
    assert "| Group | ia_yolo | rtdetr |" in text
    assert "| all | 50.0% | 40.0% |" in text
    assert (tmp_path / "out" / "comparison.png").stat().st_size > 1000


def test_compare_runs_needs_evaluated_runs(tmp_path):
    run, _ = make_run(tmp_path, "rtdetr")
    with pytest.raises(FileNotFoundError, match="src.evaluate"):
        compare_runs([run], tmp_path / "out")
