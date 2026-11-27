"""Apply a frozen OneRestore model to each original RGB frame."""
from functools import partial
from pathlib import Path
import math

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF


def checkpoint_path(settings):
    path = Path(__file__).resolve().parent / settings["onerestore_checkpoint"]
    # Runs saved before the pretrained model directory was renamed.
    if not path.exists() and settings["onerestore_checkpoint"] == "weights/onerestore.pt":
        path = Path(__file__).resolve().parent / "pretrained_weights/onerestore.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing OneRestore model: {path}. See OneRestore setup in README.md.")
    return path


def load_restorer(settings, device):
    if not settings.get("use_onerestore", False):
        return None
    path = checkpoint_path(settings)
    if str(device).isdecimal():
        device = f"cuda:{device}"
    model = torch.jit.load(str(path), map_location=device).eval()

    @torch.inference_mode()
    def restore(image):
        scene = TF.to_tensor(TF.resize(image, [224, 224])).unsqueeze(0).to(device)
        frame = TF.to_tensor(image).unsqueeze(0).to(device)
        width, height = image.size
        frame = torch.nn.functional.pad(frame, (0, -width % 8, 0, -height % 8), mode="replicate")
        result = model(frame, scene)[0, :, :height, :width]
        return TF.to_pil_image(result.clamp(0, 1).cpu())

    return restore


def load_yolo_image(dataset, restore, i, rect_mode=True, resize_short=False):
    """Restore native pixels, then reproduce the detector's input sizing."""
    with Image.open(dataset.im_files[i]) as source:
        rgb = restore(source.convert("RGB"))
    image = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    h, w = image.shape[:2]
    size = dataset.imgsz
    if rect_mode:
        ratio = size / (min(h, w) if resize_short else max(h, w))
        shape = (math.ceil(w * ratio), math.ceil(h * ratio))
        if not resize_short:
            shape = tuple(min(n, size) for n in shape)
    else:
        shape = (size, size)
    if shape != (w, h):
        image = cv2.resize(image, shape, interpolation=cv2.INTER_LINEAR)
    return image, (h, w), image.shape[:2]


def restoring_dataset_builder(base, restore):
    """Use the same per-frame loader for train, validation and held-out test."""
    class RestoredDatasetBuilder(base):
        def build_dataset(self, *args, **kwargs):
            dataset = super().build_dataset(*args, **kwargs)
            dataset.load_image = partial(load_yolo_image, dataset, restore)
            return dataset

    return RestoredDatasetBuilder
