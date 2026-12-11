"""Size-matched pure ViT detector initialized from the COCO YOLOS-Small checkpoint."""

from copy import deepcopy

import torch
from transformers import YolosForObjectDetection


def detector_config(source_config, class_names):
    config = deepcopy(source_config)
    # A 23 x 35 learned position grid matches the YOLO12l parameter budget.
    # YOLOS interpolates the grid to each image's patch layout at runtime.
    config.image_size = [23 * config.patch_size, 35 * config.patch_size]
    config.id2label = dict(enumerate(class_names))
    config.label2id = {name: index for index, name in config.id2label.items()}
    return config


@torch.no_grad()
def load_yolos_detector(checkpoint, class_names):
    source = YolosForObjectDetection.from_pretrained(checkpoint)
    config = detector_config(source.config, class_names)
    if config.image_size == source.config.image_size and config.id2label == source.config.id2label:
        return source  # Continue from the project's BDD100K checkpoint.

    detector = YolosForObjectDetection(config)
    state = source.state_dict()
    embeddings = source.vit.embeddings
    state["vit.embeddings.position_embeddings"] = embeddings.interpolation(
        embeddings.position_embeddings, config.image_size
    )
    mid = source.vit.encoder.interpolation
    state["vit.encoder.interpolation.mid_position_embeddings"] = mid(config.image_size)

    # Copy shared COCO categories and the final no-object row. A new category
    # such as rider keeps its initialized row and learns from project labels.
    old_head = source.class_labels_classifier.layers[-1]
    head = detector.class_labels_classifier.layers[-1]
    for name, index in config.label2id.items():
        if name in source.config.label2id:
            old_index = source.config.label2id[name]
            head.weight[index].copy_(old_head.weight[old_index])
            head.bias[index].copy_(old_head.bias[old_index])
    head.weight[-1].copy_(old_head.weight[-1])
    head.bias[-1].copy_(old_head.bias[-1])
    prefix = f"class_labels_classifier.layers.{len(detector.class_labels_classifier.layers) - 1}"
    state[f"{prefix}.weight"] = head.weight
    state[f"{prefix}.bias"] = head.bias
    detector.load_state_dict(state)
    return detector
