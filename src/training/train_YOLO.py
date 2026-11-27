"""Train one configured ACDC detector and return its best checkpoint."""

import torch
from pathlib import Path
from ultralytics.models.yolo.detect import DetectionTrainer
from src.models.IA_YOLO import IATrainer, legacy_yolo_modules, load_yolo_detector
from src.training.image_adjustment_previews import TrainingPreviews

# The current Ultralytics framework does not record the training split mAP.
# The class below adds uses the training images with validation preprocessing to compute a training mAP after each epoch.
class TrainingMapMixin:
    """Score the training split with validation preprocessing after each epoch."""

    def validate(self):
        metrics, fitness = super().validate()
        if metrics is None:
            return metrics, fitness

        if not hasattr(self, "training_map_validator"):
            validator = self.get_validator()
            validator.dataloader = self.get_dataloader(
                self.data["train"], batch_size=self.test_loader.batch_size, mode="val"
            )
            validator.args.plots = False
            self.training_map_validator = validator

        train_scores = self.training_map_validator(self)
        metrics["train_map50_95"] = train_scores["metrics/mAP50-95(B)"]
        return metrics, fitness


class TrainingMapTrainer(TrainingMapMixin, DetectionTrainer):
    pass


class IATrainingMapTrainer(TrainingMapMixin, IATrainer):
    pass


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


def train_yolo(settings, dataset_yaml, run_directory, previews=None, resume_from=None):
    """Fine-tune plain YOLO or YOLO with the learned image adjustment module."""

    device = select_training_device(settings["device"])
    arguments = create_yolo_training_arguments(settings, dataset_yaml, run_directory, device)
    model = load_yolo_detector(resume_from or settings["checkpoint"])
    if resume_from:
        state = model.ckpt
        epoch = state.get("epoch", -1)
        if epoch < 0 or state.get("optimizer") is None:
            raise ValueError("This checkpoint lacks resumable epoch/optimizer state. It may already be finalized.")
        if epoch + 1 >= settings["epochs"]:
            raise ValueError("The checkpoint has reached the configured epoch limit.")
        print(f"Resuming from {resume_from} at epoch {epoch + 2}/{settings['epochs']}", flush=True)
        arguments.update(resume=str(resume_from), save_dir=str(run_directory))

    compute_training_map = settings.get("compute_training_map", False)
    arguments["trainer"] = TrainingMapTrainer if compute_training_map else DetectionTrainer
    if settings["model"] == "ia_yolo":
        arguments["trainer"] = IATrainingMapTrainer if compute_training_map else IATrainer
        preview_every = settings.get("preview_every", 0)
        if preview_every:
            TrainingPreviews(every=preview_every, show=False).attach(model)

    print(f"Training device: {device}")
    if previews is not None:
        model.add_callback("on_train_epoch_end", previews.epoch_end)
    if resume_from:
        # The trainer reloads the checkpoint internally when restoring the optimizer.
        with legacy_yolo_modules():
            model.train(**arguments)
    else:
        model.train(**arguments)
    return Path(model.trainer.best).resolve()
