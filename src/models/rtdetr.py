"""RT-DETRv2 (ViT baseline) adapted to ACDC's classes."""

from copy import deepcopy

import torch


def load_rtdetr_model(checkpoint, class_names):
    """Load the pretrained detector and reuse the class rows shared with ACDC."""
    from transformers import RTDetrV2ForObjectDetection

    source = RTDetrV2ForObjectDetection.from_pretrained(checkpoint)
    config = deepcopy(source.config)
    config.id2label = dict(enumerate(class_names))
    config.label2id = {name: index for index, name in config.id2label.items()}

    # Build positions and anchors for the actual rectangular input.
    config.eval_size = None
    config.anchor_image_size = None
    model = RTDetrV2ForObjectDetection.from_pretrained(
        checkpoint, config=config, ignore_mismatched_sizes=True
    )

    source_ids = {name.casefold(): int(index) for index, name in source.config.id2label.items()}
    if "motorbike" in source_ids:
        source_ids.setdefault("motorcycle", source_ids["motorbike"])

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
