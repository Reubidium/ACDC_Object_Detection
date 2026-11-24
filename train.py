"""Dispatch a configured training experiment to its model trainer."""

from pathlib import Path
from train_YOLO import train_yolo
from train_ViT import train_rtdetr

def run_training(settings, dataset_yaml, run_directory):
    """Train one experiment selected by run.py."""
    dataset_yaml = Path(dataset_yaml).resolve()
    run_directory = Path(run_directory).resolve()
    model_type = settings["model"]
    batch_size = settings["batch_size"]
    effective_batch_size = settings["effective_batch_size"]
    if batch_size < 1 or effective_batch_size < batch_size or effective_batch_size % batch_size:
        raise ValueError("effective_batch_size must be a positive multiple of batch_size.")

    if settings.get("use_onerestore"):
        from restored_training_data import prepare_training_data
        dataset_yaml = prepare_training_data(dataset_yaml, settings)

    if model_type in {"yolo", "ia_yolo"}:
        return train_yolo(settings, dataset_yaml, run_directory)
    if model_type == "rtdetr":
        return train_rtdetr(settings, dataset_yaml, run_directory)
    raise ValueError(f"Unknown model type: {model_type!r}")
