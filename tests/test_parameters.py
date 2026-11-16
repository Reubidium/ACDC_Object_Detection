"""Checks on the experiment configs and the settings derived from them."""

from pathlib import Path

import pytest
import yaml

from src.train import (
    create_yolo_training_arguments,
    get_yolo_augmentation_arguments,
    read_training_settings,
    validate_batch_settings,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIG_FILES = sorted(CONFIG_DIR.glob("*.yaml"))

REQUIRED_SETTINGS = {
    "seed", "train_split", "image_size", "batch_size", "epochs", "patience",
    "augmentation", "effective_batch_size", "optimizer", "learning_rate",
    "weight_decay", "device", "dataloader_workers", "deterministic", "amp",
    "cache", "plots",
}
MODEL_TYPES = {"yolo", "ia_yolo", "rtdetr"}


def merged(shared, overrides):
    settings = dict(shared)
    settings.update(overrides)
    return settings


def test_expected_config_files_exist():
    assert {path.name for path in CONFIG_FILES} >= {"primary.yaml", "vit_baseline.yaml"}


@pytest.mark.parametrize("config_path", CONFIG_FILES, ids=lambda path: path.name)
def test_config_is_valid(config_path):
    shared, experiments = read_training_settings(config_path)

    assert REQUIRED_SETTINGS <= shared.keys()
    assert 0 < shared["train_split"] < 1
    for name, overrides in experiments.items():
        settings = merged(shared, overrides)
        assert settings["model"] in MODEL_TYPES, name
        assert settings["checkpoint"], name
        validate_batch_settings(settings)
        if settings["augmentation"]:
            assert settings["augmentation_settings"], name


def test_vit_baseline_matches_primary_data_and_budget():
    """The baseline must use the same split and training budget as the primary runs."""
    primary, _ = read_training_settings(CONFIG_DIR / "primary.yaml")
    baseline, _ = read_training_settings(CONFIG_DIR / "vit_baseline.yaml")
    assert primary == baseline


def test_experiment_names_are_unique_across_configs():
    names = []
    for config_path in CONFIG_FILES:
        _, experiments = read_training_settings(config_path)
        names.extend(experiments)
    assert len(names) == len(set(names))


def test_invalid_experiment_name_is_rejected(tmp_path):
    config = tmp_path / "bad.yaml"
    config.write_text(yaml.safe_dump({"shared": {}, "experiments": {"a/b": {}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid experiment name"):
        read_training_settings(config)


def test_missing_config_is_reported(tmp_path):
    with pytest.raises(ValueError):
        read_training_settings(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    "batch_size, effective_batch_size",
    [(0, 16), (4, 2), (3, 16)],
)
def test_invalid_batch_settings_are_rejected(batch_size, effective_batch_size):
    with pytest.raises(ValueError, match="effective_batch_size"):
        validate_batch_settings({"batch_size": batch_size, "effective_batch_size": effective_batch_size})


def test_augmentation_disabled_gives_identity_transforms():
    arguments = get_yolo_augmentation_arguments({"augmentation": False})
    assert arguments["augmentations"] == []
    assert all(value == 0.0 for key, value in arguments.items() if key != "augmentations")


def test_augmentation_recipe_is_applied_and_validated():
    recipe = {"hsv_v": 0.4, "fliplr": 0.5}
    arguments = get_yolo_augmentation_arguments({"augmentation": True, "augmentation_settings": recipe})
    assert arguments["hsv_v"] == 0.4 and arguments["fliplr"] == 0.5
    assert arguments["mosaic"] == 0.0

    with pytest.raises(ValueError, match="Unsupported augmentation"):
        get_yolo_augmentation_arguments({"augmentation": True, "augmentation_settings": {"mosaic": 1.0}})


def test_yolo_arguments_follow_the_config(tmp_path):
    shared, experiments = read_training_settings(CONFIG_DIR / "primary.yaml")
    settings = merged(shared, experiments["plain_yolo"])
    run_directory = tmp_path / "plain_yolo" / "run"

    arguments = create_yolo_training_arguments(settings, tmp_path / "ACDC.yaml", run_directory, "cpu")

    assert arguments["imgsz"] == settings["image_size"]
    assert arguments["batch"] == settings["batch_size"]
    assert arguments["nbs"] == settings["effective_batch_size"]
    assert arguments["lr0"] == settings["learning_rate"]
    assert arguments["amp"] is False  # AMP is only used on CUDA devices
    assert arguments["project"] == str(run_directory.parent)
    assert arguments["name"] == "run"
