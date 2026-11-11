"""
Trains YOLO jointly with an image adjustment module.
"""

from copy import copy
from pathlib import Path

import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

from image_adaptive_neural_network import ImageAdaptiveCNN


def fog_mask_from_paths(paths, device):
    """Read the known weather condition from the exported ACDC filenames."""
    return torch.tensor(
        [Path(path).name.startswith("fog_") for path in paths],
        dtype=torch.bool,
        device=device,
    )


class IADetectionModel(DetectionModel):
    def __init__(self, cfg, ch=3, nc=None, verbose=True):
        if ch != 3:
            raise ValueError("This frontend expects RGB images.")
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        with torch.random.fork_rng(devices=[]):
            self.ia_frontend = ImageAdaptiveCNN()

    def _predict_once(self, images, *args, fog_mask=None, **kwargs):
        # The parent constructor makes a temporary forward before this exists.
        if hasattr(self, "ia_frontend"):
            images = self.ia_frontend(images, fog_mask=fog_mask)
        return super()._predict_once(images, *args, **kwargs)

    def loss(self, batch, preds=None):
        # Validation can supply predictions from a forward pass it already ran.
        if preds is None and self.ia_frontend.has_defog:
            fog_mask = batch.get("fog_mask")
            if fog_mask is None and "im_file" in batch:
                fog_mask = fog_mask_from_paths(batch["im_file"], batch["img"].device)
            if fog_mask is not None:
                preds = self._predict_once(batch["img"], fog_mask=fog_mask)
        return super().loss(batch, preds=preds)


class IAValidator(DetectionValidator):
    """Supplies the fog mask during evaluation."""

    def __call__(self, *args, **kwargs):
        self._fog_hook = None
        self._fog_mask = None
        try:
            return super().__call__(*args, **kwargs)
        finally:
            if self._fog_hook is not None:
                self._fog_hook.remove()
                self._fog_hook = None
            self._fog_mask = None

    def init_metrics(self, model):
        super().init_metrics(model)
        # Standalone evaluation wraps the detector in an inference backend.
        detector = model if isinstance(model, IADetectionModel) else getattr(model, "model", None)
        if not isinstance(detector, IADetectionModel):
            raise TypeError("IAValidator requires an IA-YOLO checkpoint.")
        if detector.ia_frontend.has_defog:
            self._fog_hook = detector.ia_frontend.register_forward_pre_hook(
                self._pass_fog_mask, with_kwargs=True
            )

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        if self._fog_hook is not None:
            self._fog_mask = fog_mask_from_paths(batch["im_file"], batch["img"].device)
        return batch

    def _pass_fog_mask(self, module, args, kwargs):
        kwargs["fog_mask"] = self._fog_mask
        self._fog_mask = None
        return args, kwargs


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

    def get_validator(self):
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
