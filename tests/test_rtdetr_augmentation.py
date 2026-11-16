"""Tests for RT-DETR train augmentation and fog oversampling."""

from PIL import Image

import pytest

from src.data import (
    RTDetrDataset,
    fog_oversample_weights,
    read_rtdetr_augmentation_settings,
    weather_condition_from_filename,
)


def test_rtdetr_augmentation_settings_default_to_off():
    assert read_rtdetr_augmentation_settings({"augmentation": False}) is None


def test_rtdetr_augmentation_settings_require_known_keys():
    with pytest.raises(ValueError, match="Unsupported RT-DETR augmentation"):
        read_rtdetr_augmentation_settings({
            "augmentation": True,
            "augmentation_settings": {"fliplr": 0.5, "mosaic": 1.0},
        })


def test_rtdetr_augmentation_settings_fill_defaults():
    settings = read_rtdetr_augmentation_settings({
        "augmentation": True,
        "augmentation_settings": {"fliplr": 0.5},
    })
    assert settings["fliplr"] == 0.5
    assert settings["scale"] == 0.0
    assert settings["color_jitter"] == 0.0
    assert settings["color_jitter_conditions"] == ("night", "rain")


def test_horizontal_flip_mirrors_coco_boxes():
    image = Image.new("RGB", (100, 40), color=(10, 20, 30))
    annotations = [{"category_id": 2, "bbox": [10.0, 5.0, 20.0, 10.0], "area": 200.0, "iscrowd": 0}]
    flipped_image, flipped = RTDetrDataset._flip_left_right(image, annotations, width=100)
    assert flipped_image.size == (100, 40)
    assert flipped[0]["bbox"] == pytest.approx([70.0, 5.0, 20.0, 10.0])


def test_scale_jitter_changes_long_side(monkeypatch):
    dataset = RTDetrDataset.__new__(RTDetrDataset)
    dataset.image_size = 960
    dataset.augmentation = {"fliplr": 0.0, "scale": 0.5}
    monkeypatch.setattr("src.data.random.uniform", lambda low, high: high)
    assert dataset._target_long_side() == 1440


def test_color_jitter_only_runs_for_configured_weather(monkeypatch):
    dataset = RTDetrDataset.__new__(RTDetrDataset)
    dataset.augmentation = {
        "color_jitter": 1.0,
        "color_jitter_conditions": ("night", "rain"),
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.3,
        "hue": 0.02,
    }
    image = Image.new("RGB", (32, 32), color=(128, 128, 128))
    called = {"n": 0}

    class FakeJitter:
        def __init__(self, **kwargs):
            pass

        def __call__(self, picture):
            called["n"] += 1
            return picture

    monkeypatch.setattr("torchvision.transforms.ColorJitter", FakeJitter)
    monkeypatch.setattr("src.data.random.random", lambda: 0.0)

    assert dataset._maybe_color_jitter(image, "fog_train_0001.png") is image
    assert called["n"] == 0
    assert dataset._maybe_color_jitter(image, "night_bdd_train_x.png") is image
    assert called["n"] == 1
    assert dataset._maybe_color_jitter(image, "rain_train_0001.png") is image
    assert called["n"] == 2


def test_fog_oversample_weights():
    paths = ["fog_a.png", "night_b.png", "rain_c.png", "fog_d.png"]
    assert fog_oversample_weights(paths, 10) == [10.0, 1.0, 1.0, 10.0]
    assert weather_condition_from_filename("snow_bdd_val_x.png") == "snow"
    with pytest.raises(ValueError, match="fog_oversample"):
        fog_oversample_weights(paths, 0.5)


def test_collate_pads_scale_jittered_images_and_boxes():
    import torch

    from src.data import collate_rtdetr

    examples = [
        {
            "pixel_values": torch.zeros(3, 544, 960),
            "labels": {
                "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
                "class_labels": torch.tensor([2]),
                "orig_size": torch.tensor([544, 960]),
            },
        },
        {
            "pixel_values": torch.zeros(3, 448, 800),
            "labels": {
                "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
                "class_labels": torch.tensor([0]),
                "orig_size": torch.tensor([448, 800]),
            },
        },
    ]
    batch = collate_rtdetr(examples)
    assert batch["pixel_values"].shape == (2, 3, 544, 960)
    assert batch["labels"][1]["orig_size"].tolist() == [544, 960]
    assert batch["labels"][1]["boxes"][0].tolist() == pytest.approx(
        [0.5 * 800 / 960, 0.5 * 448 / 544, 0.2 * 800 / 960, 0.2 * 448 / 544]
    )
