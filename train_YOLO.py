"""Train one configured ACDC detector and return its best checkpoint."""

import torch
from pathlib import Path
from ultralytics import YOLO
from IA_YOLO import IATrainer
from image_adjustment_previews import TrainingPreviews

def select_training_device(device):
    """Use the requested device, or select CUDA, MPS, then CPU."""
    if device != "auto":
        return device

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_yolo_augmentation_arguments(settings):
    """Start with identity transforms, then apply the selected augmentation recipe."""
    training_settings = {
        arg: 0.0
        for arg in (
            "degrees", "translate", "scale", "shear", "perspective",
            "hsv_h", "hsv_s", "hsv_v", "flipud", "fliplr",
            "mosaic", "mixup", "cutmix", "copy_paste", "bgr",
        )
    }
    if settings["augmentation"]:
        recipe = settings["augmentation_settings"]
        # These transforms work with rectangular batches at native resolution
        allowed = {"hsv_h", "hsv_s", "hsv_v", "flipud", "fliplr"}
        unsupported = recipe.keys() - allowed
        if unsupported:
            raise ValueError(f"Unsupported augmentation options: {', '.join(sorted(unsupported))}")
        training_settings.update(recipe)

    # An empty list also disables optional default Albumentations transforms
    training_settings["augmentations"] = []
    return training_settings


def create_yolo_training_arguments(settings, dataset_yaml, run_directory, device):
    """Translate shared experiment settings into Ultralytics training arguments."""
    arguments = {
        "data": str(dataset_yaml),
        "imgsz": settings["image_size"],
        "batch": settings["batch_size"],
        "nbs": settings["effective_batch_size"],
        "epochs": settings["epochs"],
        "patience": settings["patience"],
        "optimizer": settings["optimizer"],
        "lr0": settings["learning_rate"],
        "warmup_epochs": settings.get("warmup_epochs", 3.0),
        "warmup_bias_lr": settings.get("warmup_bias_lr", 0.0),
        "weight_decay": settings["weight_decay"],
        "seed": settings["seed"],
        "deterministic": settings["deterministic"],
        "device": device,
        "amp": settings["amp"] and (device.startswith("cuda") or device.isdecimal()),
        "workers": settings["dataloader_workers"],
        "cache": settings["cache"],
        "plots": settings["plots"],
        "rect": True,
        "save": True,
        "val": True,
        "project": str(run_directory.parent),
        "name": run_directory.name,
        "exist_ok": True,
    }
    arguments.update(get_yolo_augmentation_arguments(settings))
    return arguments


def train_yolo(settings, dataset_yaml, run_directory):
    """Fine-tune plain YOLO or YOLO with the learned image adjustment module."""

    device = select_training_device(settings["device"])
    arguments = create_yolo_training_arguments(settings, dataset_yaml, run_directory, device)
    model = YOLO(settings["checkpoint"], task="detect")

    if settings["model"] == "ia_yolo":
        arguments["trainer"] = IATrainer
        preview_every = settings.get("preview_every", 0)
        if preview_every:
            TrainingPreviews(every=preview_every, show=False).attach(model)

    print(f"Training device: {device}")
    model.train(**arguments)
    return Path(model.trainer.best).resolve()
