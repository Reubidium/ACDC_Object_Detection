"""Dispatch a configured training experiment to its model trainer."""

from pathlib import Path
from src.training.train_YOLO import train_yolo
from src.training.train_ViT import train_transformer_detector

def run_training(settings, dataset_yaml, run_directory, resume_from=None):
    """Train one experiment selected by run.py."""
    dataset_yaml = Path(dataset_yaml).resolve()
    run_directory = Path(run_directory).resolve()
    model_type = settings["model"]
    batch_size = settings["batch_size"]
    effective_batch_size = settings["effective_batch_size"]
    if batch_size < 1 or effective_batch_size < batch_size or effective_batch_size % batch_size:
        raise ValueError("effective_batch_size must be a positive multiple of batch_size.")

    previews = None
    if settings.get("use_onerestore"):
        from src.datasets.restored_training_data import prepare_training_data
        from src.training.image_adjustment_previews import RestorationPreviews
        original_yaml = dataset_yaml
        dataset_yaml = prepare_training_data(original_yaml, settings)
        interval = settings.get("onerestore_preview_every", 5)
        if interval:
            previews = RestorationPreviews(original_yaml, dataset_yaml, run_directory, interval)
            if resume_from is None:
                previews.save(0)

    if model_type in {"yolo", "ia_yolo"}:
        return train_yolo(settings, dataset_yaml, run_directory, previews, resume_from)
    if model_type in {"rtdetr", "yolos"}:
        return train_transformer_detector(settings, dataset_yaml, run_directory, previews)
    raise ValueError(f"Unknown model type: {model_type!r}")
