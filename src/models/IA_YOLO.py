"""
Trains YOLO jointly with an image adjustment module.
"""

import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel, temporary_modules
from ultralytics.models.yolo.detect import DetectionTrainer

from src.models.image_adaptive_neural_network import ImageAdaptiveCNN


def legacy_yolo_modules():
    """Support checkpoints pickled before the project moved into src/."""
    return temporary_modules({
        "IA_YOLO": "src.models.IA_YOLO",
        "image_adaptive_neural_network": "src.models.image_adaptive_neural_network",
    })


def load_yolo_detector(checkpoint):
    with legacy_yolo_modules():
        return YOLO(str(checkpoint), task="detect")


class IADetectionModel(DetectionModel):
    def __init__(self, cfg, ch=3, nc=None, verbose=True):
        if ch != 3:
            raise ValueError("This frontend expects RGB images.")
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        with torch.random.fork_rng(devices=[]):
            self.ia_frontend = ImageAdaptiveCNN()

    def _predict_once(self, images, *args, **kwargs):
        # The parent constructor makes a temporary forward before this exists.
        if hasattr(self, "ia_frontend"):
            images = self.ia_frontend(images)
        return super()._predict_once(images, *args, **kwargs)


class IATrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("Start with the supplied pretrained detector checkpoint.")
        model = IADetectionModel(cfg, nc=self.data["nc"], verbose=verbose)
        # Set class names first so pretrained class-specific weights map correctly.
        if hasattr(self, "set_model_names_for_load"):
            model = self.set_model_names_for_load(model)
        model.load(weights, verbose=verbose)
        return model


TRAINING_SETTINGS = dict(
    optimizer="AdamW", lr0=1e-4, seed=0, deterministic=True,
    freeze=0, amp=False, workers=0, patience=20,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, fliplr=0.0, flipud=0.0,
    translate=0.0, scale=0.0, mosaic=0.0, mixup=0.0, copy_paste=0.0,
    degrees=0.0, shear=0.0, perspective=0.0,
)
