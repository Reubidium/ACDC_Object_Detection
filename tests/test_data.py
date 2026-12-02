"""Tests for the ACDC data pipeline that need no downloaded dataset."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from src.data import (
    ACDC_YAML,
    build_dataset_yaml,
    CLASS_NAME_TO_ID,
    CLASSES,
    CONDITIONS,
    NUM_IMAGES_PER_WEATHER,
    RTDetrDataset,
    acdc_box_to_yolo,
    get_YOLO_labels,
    VALIDATION_RECORDINGS,
    check_acdc_recording_split,
    check_acdc_train_counts,
    check_official_bdd_counts,
    split_acdc_records_by_recording,
    split_pooled,
    split_summary,
    subset_filenames,
    read_preprocessing_settings,
    read_rtdetr_dataset_config,
    validate_existing_yolo_split_files,
)
from src.utils import DEFAULT_CONFIG_PATH


def fake_dataset(source, per_condition, prefix=""):
    """Mimic a dataset's records: ``per_condition`` images for each of the four weathers."""
    records = []
    for weather in CONDITIONS:
        for number in range(per_condition):
            records.append({
                "condition": weather,
                "image_id": len(records),
                "filename": f"{weather}_{prefix}{source}_{number:04d}.png",
            })
    return SimpleNamespace(records=records)


def fake_train_dataset():
    """Mimic ACDCDetection's official train records: 400 images for each of the four weathers."""
    return fake_dataset("train", NUM_IMAGES_PER_WEATHER)


def test_class_mapping_covers_all_acdc_classes():
    assert len(CLASSES) == 8
    assert CLASS_NAME_TO_ID == {name: index for index, name in enumerate(CLASSES)}
    assert ACDC_YAML["nc"] == len(ACDC_YAML["names"]) == 8


def test_box_conversion_to_normalized_yolo():
    center_x, center_y, width, height = acdc_box_to_yolo([100, 200, 50, 100], 1000, 2000)
    assert (center_x, center_y, width, height) == pytest.approx((0.125, 0.125, 0.05, 0.05))


def test_yolo_labels_are_sorted_and_use_class_ids():
    image = Image.new("RGB", (100, 100))
    objects = [
        {"name": "car", "bbox": [50, 50, 20, 20]},
        {"name": "person", "bbox": [0, 0, 10, 10]},
    ]
    labels = get_YOLO_labels(image, objects)
    assert labels == sorted(labels)
    assert [line.split()[0] for line in labels] == [str(CLASS_NAME_TO_ID["person"]), str(CLASS_NAME_TO_ID["car"])]
    assert all(len(line.split()) == 5 for line in labels)


def split_names(splits):
    return {name: sorted(subset_filenames(subset)) for name, subset in splits.items()}


def test_recording_holdout_keeps_one_drive_per_weather():
    records = []
    for condition, held in VALIDATION_RECORDINGS.items():
        records.append({"condition": condition, "image_path": f"rgb/{condition}/train/GOPR{held}/a.png"})
        records.append({"condition": condition, "image_path": f"rgb/{condition}/train/GOPR0001/b.png"})
    train, val = split_acdc_records_by_recording(records)
    assert len(train) == 4 and len(val) == 4
    assert {Path(record["image_path"]).parent.name[-4:] for record in val} == set(VALIDATION_RECORDINGS.values())
    with pytest.raises(ValueError, match="1,246 train"):
        check_acdc_recording_split(train, val, [])
    with pytest.raises(ValueError, match="69,863"):
        check_official_bdd_counts(40000, 10000)


def test_pooled_split_is_stratified_disjoint_and_reproducible():
    acdc = fake_train_dataset()
    splits = split_pooled([acdc], train_split=0.8, seed=8)
    names = split_names(splits)

    assert len(splits["train"]) == 1280 and len(splits["val"]) == 320  # 80 / 20
    assert set(names["train"]).isdisjoint(names["val"])
    assert sorted(names["train"] + names["val"]) == sorted(r["filename"] for r in acdc.records)
    for weather in CONDITIONS:
        assert sum(name.startswith(f"{weather}_") for name in names["val"]) == 80

    assert names == split_names(split_pooled([acdc], train_split=0.8, seed=8))
    assert names != split_names(split_pooled([acdc], train_split=0.8, seed=9))


def test_pooled_split_mixes_acdc_and_bdd100k_at_the_same_ratio_per_weather():
    acdc = fake_train_dataset()
    bdd = fake_dataset("train", 100, prefix="bdd_")
    splits = split_pooled([acdc, bdd], train_split=0.8, seed=8)
    names = split_names(splits)
    summary = split_summary(splits)

    assert len(splits["train"]) == 4 * 400 * 0.8 + 4 * 100 * 0.8
    assert len(splits["val"]) == 4 * 500 * 0.2
    for weather in CONDITIONS:
        assert summary["train"][weather] == {"acdc": 320, "bdd100k": 80}  # both sources reach both splits
        assert summary["val"][weather] == {"acdc": 80, "bdd100k": 20}
    assert set(names["train"]).isdisjoint(names["val"])


def test_pooled_split_handles_uneven_weather_counts():
    dataset = fake_dataset("x", 10)
    dataset.records += [dict(r, filename=f"fog_extra_{i}.png") for i, r in enumerate(dataset.records[:3])]  # 3 more fog
    splits = split_pooled([dataset], train_split=0.8, seed=1)
    fog_train = sum(name.startswith("fog_") for name in subset_filenames(splits["train"]))
    assert fog_train == int(0.8 * 13)


def test_acdc_train_counts_are_checked():
    check_acdc_train_counts(fake_train_dataset())
    dataset = fake_train_dataset()
    dataset.records.pop()
    with pytest.raises(ValueError, match="Expected 400"):
        check_acdc_train_counts(dataset)


def test_preprocessing_settings_come_from_primary_config():
    settings = read_preprocessing_settings(DEFAULT_CONFIG_PATH)
    assert settings["seed"] == 8
    assert settings["train_split"] == pytest.approx(0.8)
    assert settings["val_split"] == pytest.approx(0.2)


def test_existing_export_files_must_belong_to_the_split(tmp_path):
    records = [{"filename": "fog_train_000001_a.png"}]
    subset = SimpleNamespace(dataset=SimpleNamespace(records=records), indices=[0])
    splits = {"train": subset}

    images = tmp_path / "images" / "train"
    images.mkdir(parents=True)
    (images / "fog_train_000001_a.png").touch()
    validate_existing_yolo_split_files(splits, output_root=tmp_path)  # matches: no error

    (images / "stray.png").touch()
    with pytest.raises(ValueError, match="Export stopped"):
        validate_existing_yolo_split_files(splits, output_root=tmp_path)


def test_rtdetr_dataset_config_resolves_splits_and_class_order(tmp_path):
    dataset_yaml = tmp_path / "ACDC.yaml"
    dataset_yaml.write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  1: b\n  0: a\n",
        encoding="utf-8",
    )
    train, val, names = read_rtdetr_dataset_config(dataset_yaml)
    assert train == tmp_path / "images" / "train"
    assert val == tmp_path / "images" / "val"
    assert names == ["a", "b"]


def test_rtdetr_images_are_resized_and_padded_to_multiples_of_32(tmp_path):
    folder = tmp_path / "images" / "train"
    folder.mkdir(parents=True)
    Image.new("RGB", (200, 100)).save(folder / "fog_a.png")

    dataset = RTDetrDataset(folder, processor=None, image_size=100)
    image, width, height = dataset._prepare_image(folder / "fog_a.png")
    padded = dataset.pad_bottom_right(image)

    assert (width, height) == (100, 50)  # long side scaled to image_size
    assert image.size == (100, 50)
    assert padded.size == (128, 64)  # padded on the bottom/right only
    assert len(dataset) == 1


def test_rtdetr_dataset_requires_exported_images(tmp_path):
    with pytest.raises(ValueError, match="No exported PNGs"):
        RTDetrDataset(tmp_path, processor=None, image_size=100)


def test_dataset_yaml_points_at_the_export_folder(tmp_path):
    description = build_dataset_yaml(tmp_path)
    assert Path(description["path"]) == tmp_path.resolve()
    assert description["nc"] == len(description["names"]) == 8
