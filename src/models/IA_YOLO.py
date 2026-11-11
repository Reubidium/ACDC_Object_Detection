"""
Integrates Image Adaptive CNN into YOLO model. Defines the custom model,
trainer, and shared training settings so that the Image Adaptive CNN and
YOLO model can learn together.
"""

import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect import DetectionTrainer

from .image_adaptive_neural_network import ImageAdaptiveCNN


class IADetectionModel(DetectionModel):
    # Add an image-adjustment frontend before the detector while keeping RGB input.
    def __init__(self, cfg, ch=3, nc=None, verbose=True):
        if ch != 3:
            raise ValueError("This frontend expects RGB images.")
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        with torch.random.fork_rng(devices=[]):
            self.ia_frontend = ImageAdaptiveCNN()

    # Adjust each image before passing it through the detector.
    def _predict_once(self, images, *args, **kwargs):
        # The parent constructor makes a temporary forward before this exists.
        if hasattr(self, "ia_frontend"):
            images = self.ia_frontend(images)
        return super()._predict_once(images, *args, **kwargs)


class IATrainer(DetectionTrainer):
    # Create the integrated model and initialize its detector from pretrained weights.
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
