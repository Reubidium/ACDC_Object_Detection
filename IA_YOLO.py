"""
Integrates Image Adaptive CNN into YOLO model. Defines the custom model,
trainer, and shared training settings so that the Image Adaptive CNN and
YOLO model can learn together.
"""

import torch
from copy import copy
from pathlib import Path
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.models.yolo.detect import DetectionValidator

from image_adaptive_neural_network import ImageAdaptiveCNN


class IADetectionModel(DetectionModel):
    # Add an image-adjustment frontend before the detector while keeping RGB input.
    def __init__(self, cfg, ch=3, nc=None, verbose=True):
        if ch != 3:
            raise ValueError("This frontend expects RGB images.")
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        with torch.random.fork_rng(devices=[]):
            self.ia_frontend = ImageAdaptiveCNN()

    # Need to update!!!!!!!!!!!!!!!!!!!!!!!
    def _predict_once(self, images, *args, fog_mask=None, **kwargs):
        if hasattr(self, "ia_frontend"):
            images = self.ia_frontend(images, fog_mask=fog_mask)
        return super()._predict_once(images, *args, **kwargs)

    def loss(self, batch, preds=None):
        if preds is not None:
            return super().loss(batch, preds=preds)

        fog_mask = batch.get("fog_mask")
        if fog_mask is None and "im_file" in batch:
            images = batch["img"]
            fog_mask = torch.tensor(
                [Path(path).name.startswith("fog_") for path in batch["im_file"]],
                dtype=torch.bool,
                device=images.device,
            )

        if fog_mask is not None:
            preds = self._predict_once(batch["img"], fog_mask=fog_mask)
        return super().loss(batch, preds=preds)

class IAValidator(DetectionValidator):
    def __call__(self, *args, **kwargs):
        self._fog_hook = None
        self._fog_mask = None
        try:
            return super().__call__(*args, **kwargs)
        finally:
            if self._fog_hook is not None:
                self._fog_hook.remove()
            self._fog_mask = None

    def init_metrics(self, model):
        super().init_metrics(model)

        detector = model
        if not isinstance(detector, IADetectionModel):
            detector = getattr(model, "model", None)

        if not isinstance(detector, IADetectionModel):
            raise RuntimeError(
                f"Expected IADetectionModel for validation, got "
                f"{type(detector).__name__} from {type(model).__name__}."
            )

        self._fog_hook = detector.ia_frontend.register_forward_pre_hook(
            self._pass_fog_mask, with_kwargs=True
        )

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        self._fog_mask = torch.tensor(
            [Path(path).name.startswith("fog_") for path in batch["im_file"]],
            dtype=torch.bool,
            device=batch["img"].device,
        )
        return batch

    def _pass_fog_mask(self, module, args, kwargs):
        if self._fog_mask is not None:
            kwargs["fog_mask"] = self._fog_mask
            self._fog_mask = None
        return args, kwargs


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

    def get_validator(self):
        self.loss_names = ("box_loss", "cls_loss", "dfl_loss")
        return IAValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks,
        )


TRAINING_SETTINGS = dict(
    optimizer="AdamW", lr0=1e-4, seed=0, deterministic=True,
    freeze=0, amp=False, workers=0, patience=20,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, fliplr=0.0, flipud=0.0,
    translate=0.0, scale=0.0, mosaic=0.0, mixup=0.0, copy_paste=0.0,
    degrees=0.0, shear=0.0, perspective=0.0,
)
