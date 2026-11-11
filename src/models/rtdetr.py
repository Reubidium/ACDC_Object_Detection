"""Pretrained RT-DETRv2-S and an adapter for ACDC annotations."""

from copy import deepcopy
import random

from PIL import ImageOps
import torch
from transformers import RTDetrImageProcessor, RTDetrV2Config, RTDetrV2ForObjectDetection

from src.data import CLASSES
from src.models.crowd_loss import configure_crowd_loss

ID2LABEL = dict(enumerate(CLASSES))
LABEL2ID = {name: index for index, name in ID2LABEL.items()}


def build_model(config, checkpoint=None):
    source = checkpoint or config['model']['checkpoint']
    options = {} if checkpoint else dict(
        num_labels=len(CLASSES), id2label=ID2LABEL, label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    model = RTDetrV2ForObjectDetection.from_pretrained(source, **options)
    if not checkpoint:
        model.config.crowd_policy = config['model']['crowd_policy']
        model.config.crowd_ioa_threshold = config['model'].get('crowd_ioa_threshold', 0.5)
    configure_crowd_loss(model)
    if model.config.id2label != ID2LABEL:
        raise ValueError('Checkpoint class mapping does not match ACDC.')
    processor = RTDetrImageProcessor.from_pretrained(source)
    size = config['model']['image_size']
    processor.size = {'height': size, 'width': size}
    # Avoid fixed COCO inference anchors when changing resolution for smoke tests.
    model.config.anchor_image_size = None
    model.config.eval_size = None
    model.model.encoder.eval_size = None
    return model, processor


def build_model_for_resume(state):
    """Rebuild locally from the snapshot; no pretrained download is required."""
    config = RTDetrV2Config.from_dict(state['model_config'])
    if config.id2label != ID2LABEL:
        raise ValueError('Checkpoint class mapping does not match ACDC.')
    model = configure_crowd_loss(RTDetrV2ForObjectDetection(config))
    processor = RTDetrImageProcessor.from_dict(state['processor_config'])
    return model, processor


class DetectionCollator:
    """Keep original targets for metrics; create separate training labels.

    Crowd boxes are preserved in records and COCO ground truth, but excluded
    from matching as in the upstream implementation. With crowd_aware=True,
    separate normalized crowd regions are passed to the custom ignore loss.
    """

    def __init__(self, processor, training=False, flip_probability=0.0, crowd_aware=False):
        self.processor = processor
        self.training = training
        self.crowd_aware = crowd_aware
        self.flip_probability = flip_probability

    def __call__(self, batch):
        images, targets, annotations = [], [], []
        for image, original in batch:
            target = deepcopy(original)
            if self.training and not target['has_annotations']:
                raise ValueError('Unlabeled test images cannot be used for training.')
            if self.training and random.random() < self.flip_probability:
                image = ImageOps.mirror(image)
                for obj in target['objects']:
                    x, y, w, h = obj['bbox']
                    obj['bbox'] = [image.width - x - w, y, w, h]
            images.append(image)
            targets.append(target)
            if self.training:
                objects = []
                for obj in target['objects']:
                    if obj['iscrowd']:
                        continue
                    objects.append(dict(
                        id=obj['id'], image_id=target['image_id'],
                        category_id=LABEL2ID[obj['name']], bbox=obj['bbox'],
                        area=obj['area'], iscrowd=0,
                    ))
                annotations.append({'image_id': target['image_id'], 'annotations': objects})
        inputs = self.processor(
            images=images, annotations=annotations if self.training else None,
            return_tensors='pt',
        )
        if self.training and self.crowd_aware:
            for label, target in zip(inputs['labels'], targets):
                crowds = [o for o in target['objects'] if o['iscrowd']]
                boxes = []
                for obj in crowds:
                    x, y, w, h = obj['bbox']
                    boxes.append([x / target['width'], y / target['height'],
                                  (x + w) / target['width'], (y + h) / target['height']])
                label['crowd_boxes'] = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
                label['crowd_class_labels'] = torch.tensor(
                    [LABEL2ID[o['name']] for o in crowds], dtype=torch.long)
        return inputs, targets


def move_inputs(inputs, device):
    return {key: ([{k: v.to(device) if torch.is_tensor(v) else v
                    for k, v in label.items()} for label in value]
                  if key == 'labels' else value.to(device))
            for key, value in inputs.items()}


def optimizer_groups(model, learning_rate, backbone_learning_rate):
    backbone, rest = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone if 'backbone' in name else rest).append(parameter)
    return [{'params': backbone, 'lr': backbone_learning_rate},
            {'params': rest, 'lr': learning_rate}]
