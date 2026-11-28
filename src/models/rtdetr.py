"""RT-DETRv2 (ViT baseline) adapted to ACDC's classes."""

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from .image_adaptive import ImageAdaptiveCNN

FRONTEND_WEIGHTS = "ia_frontend.pt"


def class_source_ids(id2label):
    """Map ACDC class names onto COCO rows, including the two names that differ."""
    source_ids = {str(name).casefold(): int(index) for index, name in id2label.items()}
    if "motorbike" in source_ids:
        source_ids.setdefault("motorcycle", source_ids["motorbike"])
    # COCO has no rider. Person is the closest pretrained row.
    if "person" in source_ids:
        source_ids.setdefault("rider", source_ids["person"])
    return source_ids


class IARTDetr(nn.Module):
    """RT-DETR with the image-adaptive filters trained jointly in front of it."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        with torch.random.fork_rng(devices=[]):
            self.ia_frontend = ImageAdaptiveCNN()

    def forward(self, pixel_values, labels=None, fog_mask=None):
        working = pixel_values.float()
        if working.is_cuda:
            with torch.autocast("cuda", enabled=False):
                adjusted = self.ia_frontend(working, fog_mask=fog_mask)
        else:
            adjusted = self.ia_frontend(working, fog_mask=fog_mask)
        arguments = {"pixel_values": adjusted.to(dtype=pixel_values.dtype)}
        if labels is not None:
            arguments["labels"] = labels
        return self.detector(**arguments)

    def save_pretrained(self, path):
        path = Path(path)
        self.detector.save_pretrained(path)
        torch.save(self.ia_frontend.state_dict(), path / FRONTEND_WEIGHTS)


def load_rtdetr_model(checkpoint, class_names):
    """Load the pretrained detector and reuse the class rows shared with ACDC."""
    from transformers import RTDetrV2ForObjectDetection

    source = RTDetrV2ForObjectDetection.from_pretrained(checkpoint)
    # Stage transfer/resume with identical classes must preserve every trained head.
    source_names = [source.config.id2label[index] for index in range(len(source.config.id2label))]
    if source_names == list(class_names):
        source.config.eval_size = None
        source.config.anchor_image_size = None
        return source
    config = deepcopy(source.config)
    config.id2label = dict(enumerate(class_names))
    config.label2id = {name: index for index, name in config.id2label.items()}

    # Build positions and anchors for the actual rectangular input.
    config.eval_size = None
    config.anchor_image_size = None
    model = RTDetrV2ForObjectDetection.from_pretrained(
        checkpoint, config=config, ignore_mismatched_sizes=True
    )

    source_ids = class_source_ids(source.config.id2label)

    source_heads = [source.model.enc_score_head, *source.model.decoder.class_embed, *source.class_embed]
    target_heads = [model.model.enc_score_head, *model.model.decoder.class_embed, *model.class_embed]
    with torch.no_grad():
        for target_id, name in enumerate(class_names):
            source_id = source_ids.get(name.casefold())
            if source_id is None:
                continue
            for target_head, source_head in zip(target_heads, source_heads, strict=True):
                target_head.weight[target_id].copy_(source_head.weight[source_id])
                target_head.bias[target_id].copy_(source_head.bias[source_id])
            model.model.denoising_class_embed.weight[target_id].copy_(
                source.model.denoising_class_embed.weight[source_id]
            )
        model.model.denoising_class_embed.weight[-1].copy_(source.model.denoising_class_embed.weight[-1])

    return model


def prepare_rtdetr(checkpoint, class_names, image_adaptive=False):
    """Load RT-DETR and, when requested, the image-adaptive front end.

    A fresh front end starts near the identity. A checkpoint that already contains
    ``ia_frontend.pt`` restores those trained filter weights.
    """
    detector = load_rtdetr_model(checkpoint, class_names)
    if not image_adaptive:
        return detector
    model = IARTDetr(detector)
    weights = Path(checkpoint) / FRONTEND_WEIGHTS
    if weights.is_file():
        model.ia_frontend.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        print(f"Loaded image-adaptive front end from {weights}", flush=True)
    else:
        print("Image-adaptive front end starts near identity.", flush=True)
    return model
