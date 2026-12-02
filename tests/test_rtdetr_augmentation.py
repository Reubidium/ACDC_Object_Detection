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


def test_rtdetr_augmentation_settings_keep_hsv_and_flip_only():
    settings = read_rtdetr_augmentation_settings({
        "augmentation": True,
        "augmentation_settings": {"hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "fliplr": 0.5},
    })
    assert settings == {"hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "fliplr": 0.5}
    with pytest.raises(ValueError, match="Unsupported RT-DETR augmentation"):
        read_rtdetr_augmentation_settings({
            "augmentation": True,
            "augmentation_settings": {"fliplr": 0.5, "scale": 0.5},
        })


def test_horizontal_flip_mirrors_coco_boxes():
    image = Image.new("RGB", (100, 40), color=(10, 20, 30))
    annotations = [{"category_id": 2, "bbox": [10.0, 5.0, 20.0, 10.0], "area": 200.0, "iscrowd": 0}]
    flipped_image, flipped = RTDetrDataset._flip_left_right(image, annotations, width=100)
    assert flipped_image.size == (100, 40)
    assert flipped[0]["bbox"] == pytest.approx([70.0, 5.0, 20.0, 10.0])


def test_fog_oversample_weights():
    paths = ["fog_a.png", "night_b.png", "rain_c.png", "fog_d.png"]
    assert fog_oversample_weights(paths, 10) == [10.0, 1.0, 1.0, 10.0]
    assert weather_condition_from_filename("snow_bdd_val_x.png") == "snow"
    with pytest.raises(ValueError, match="fog_oversample"):
        fog_oversample_weights(paths, 0.5)


def test_collate_pads_different_aspect_ratios_and_boxes():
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
