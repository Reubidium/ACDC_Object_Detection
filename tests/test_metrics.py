"""Tests for the detection metrics (mAP50-90, mAP50, mAP75, recall)."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchmetrics")
pytest.importorskip("pycocotools")

import torch

from src.metrics import (
    COLUMNS,
    IOU_THRESHOLDS,
    compute_average_precision,
    format_average_precision,
    save_average_precision,
)

CLASS_NAMES = ["person", "car"]


def make_data(shift=0.0):
    """Two images; predictions are the true boxes moved right by ``shift`` pixels."""
    truth = {
        "fog_a.png": {"boxes": torch.tensor([[10.0, 10.0, 110.0, 110.0]]), "labels": torch.tensor([1])},
        "rain_b.png": {"boxes": torch.tensor([[20.0, 20.0, 120.0, 120.0]]), "labels": torch.tensor([0])},
    }
    predictions = {
        name: {
            "boxes": target["boxes"] + torch.tensor([shift, 0.0, shift, 0.0]),
            "labels": target["labels"],
            "scores": torch.tensor([0.9]),
        }
        for name, target in truth.items()
    }
    weather = {"fog": ["fog_a.png"], "rain": ["rain_b.png"], "night": []}
    return predictions, truth, weather


def test_iou_thresholds_cover_held_out_scoring_range():
    assert IOU_THRESHOLDS[0] == 0.5 and IOU_THRESHOLDS[-1] == 0.9 and len(IOU_THRESHOLDS) == 9


def test_perfect_predictions_score_one_everywhere():
    rows = compute_average_precision(*make_data(), CLASS_NAMES)
    by_name = {(group, name): scores for group, name, _, scores in rows}

    assert list(by_name) == [
        ("overall", "all"), ("class", "person"), ("class", "car"),
        ("weather", "fog"), ("weather", "rain"), ("weather", "night"),
    ]
    for key in [("overall", "all"), ("class", "car"), ("weather", "fog")]:
        assert all(by_name[key][column] == pytest.approx(1.0) for column in COLUMNS)
    assert all(value == -1.0 for value in by_name[("weather", "night")].values())  # no images


def test_loose_boxes_lower_map50_90_more_than_map50():
    # A 20 px shift on 100 px boxes gives IoU 0.667: a hit at 0.50, a miss at 0.75 and above.
    rows = compute_average_precision(*make_data(shift=20.0), CLASS_NAMES)
    scores = rows[0][3]
    assert scores["map50"] == pytest.approx(1.0)
    assert scores["map75"] == pytest.approx(0.0)
    assert 0.0 < scores["map50_90"] < scores["map50"]


def test_table_and_csv_include_every_metric(tmp_path):
    rows = compute_average_precision(*make_data(), CLASS_NAMES)
    table = format_average_precision(rows)
    assert "mAP50-90" in table and "mAP50" in table and "mAP75" in table and "n/a" in table

    path = save_average_precision(rows, tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "group,name,images,map50_90,map50,map75,recall100"
    assert lines[1].startswith("overall,all,2,1.000000")
    assert lines[-1].endswith(",,,,")  # the empty "night" group is blank
