"""Experimental class-specific crowd ignore loss for RT-DETRv2.

Extends Transformers 4.57.3 RTDetrLoss (Apache-2.0, Hugging Face/Baidu).
Hungarian matching and box losses remain upstream. Only negative varifocal
terms of unmatched queries with sufficient crowd intersection/predicted area
are removed. The rule also applies to auxiliary, encoder and denoising outputs.
"""

import torch
import torch.nn.functional as F
from transformers.loss.loss_rt_detr import RTDetrLoss
from transformers.image_transforms import center_to_corners_format

POLICY = 'ignore_unmatched_same_class_crowd'


class CrowdAwareRTDetrLoss(RTDetrLoss):
    def __init__(self, config):
        super().__init__(config)
        self.crowd_ioa_threshold = config.crowd_ioa_threshold
        if not 0 < self.crowd_ioa_threshold <= 1:
            raise ValueError('crowd_ioa_threshold must be in (0, 1].')

    @torch.no_grad()
    def ignore_mask(self, outputs, targets, indices):
        """Return [batch, query, class] mask; matched queries never get ignored."""
        logits = outputs['logits']
        mask = torch.zeros_like(logits, dtype=torch.bool)
        # Float32 geometry avoids underflow for small boxes during mixed precision.
        predicted = center_to_corners_format(outputs['pred_boxes'].detach().float())
        for batch, (target, (matched, _)) in enumerate(zip(targets, indices)):
            crowds = target.get('crowd_boxes')
            if crowds is None or crowds.numel() == 0:
                continue
            crowds = crowds.to(device=logits.device, dtype=torch.float32)
            classes = target['crowd_class_labels'].to(logits.device)
            boxes = predicted[batch]
            lo = torch.maximum(boxes[:, None, :2], crowds[None, :, :2])
            hi = torch.minimum(boxes[:, None, 2:], crowds[None, :, 2:])
            intersection = (hi - lo).clamp(min=0).prod(-1)
            area = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(-1)
            overlap = (intersection / area[:, None].clamp(min=1e-12)) >= self.crowd_ioa_threshold
            for category in classes.unique():
                mask[batch, :, category] = overlap[:, classes == category].any(dim=1)
            mask[batch, matched] = False
        return mask

    def loss_labels_vfl(self, outputs, targets, indices, num_boxes, log=True):
        # Keep the upstream computation for images with no relevant crowd overlap.
        ignored = self.ignore_mask(outputs, targets, indices)
        if not ignored.any():
            return super().loss_labels_vfl(outputs, targets, indices, num_boxes, log)
        # Every ignored entry is an unmatched negative target. Zeroing its logit
        # gradient alone is insufficient: its contribution must also be removed
        # from the scalar loss. Use upstream positive/negative target construction.
        from transformers.loss.loss_rt_detr import box_iou
        idx = self._get_source_permutation_idx(indices)
        logits = outputs['logits']
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][j] for t, (_, j) in zip(targets, indices)])
        ious, _ = box_iou(center_to_corners_format(src_boxes.detach()),
                          center_to_corners_format(target_boxes))
        classes = torch.full(logits.shape[:2], self.num_classes, dtype=torch.int64, device=logits.device)
        classes[idx] = torch.cat([t['class_labels'][j] for t, (_, j) in zip(targets, indices)])
        target = F.one_hot(classes, num_classes=self.num_classes + 1)[..., :-1]
        quality = torch.zeros_like(classes, dtype=logits.dtype)
        quality[idx] = torch.diag(ious).to(quality.dtype)
        target_score = quality.unsqueeze(-1) * target
        weight = self.alpha * logits.detach().sigmoid().pow(self.gamma) * (1 - target) + target_score
        terms = F.binary_cross_entropy_with_logits(logits, target_score, weight=weight, reduction='none')
        terms = terms.masked_fill(ignored, 0)
        return {'loss_vfl': terms.mean(1).sum() * logits.shape[1] / num_boxes}


def crowd_detection_loss(logits, labels, device, pred_boxes, config,
                         outputs_class=None, outputs_coord=None,
                         enc_topk_logits=None, enc_topk_bboxes=None,
                         denoising_meta_values=None, **kwargs):
    """Assemble all RT-DETR loss branches without modifying global library state."""
    criterion = CrowdAwareRTDetrLoss(config).to(device)
    outputs = {'logits': logits, 'pred_boxes': pred_boxes}
    auxiliary = None
    if config.auxiliary_loss:
        if denoising_meta_values is not None:
            dn_coord, outputs_coord = torch.split(outputs_coord, denoising_meta_values['dn_num_split'], dim=2)
            dn_class, outputs_class = torch.split(outputs_class, denoising_meta_values['dn_num_split'], dim=2)
        auxiliary = [dict(logits=outputs_class[:, i], pred_boxes=outputs_coord[:, i])
                     for i in range(outputs_class.shape[1] - 1)]
        auxiliary.append(dict(logits=enc_topk_logits, pred_boxes=enc_topk_bboxes))
        outputs['auxiliary_outputs'] = auxiliary
        if denoising_meta_values is not None:
            outputs['dn_auxiliary_outputs'] = [dict(logits=dn_class[:, i], pred_boxes=dn_coord[:, i])
                                              for i in range(dn_class.shape[1])]
            outputs['denoising_meta_values'] = denoising_meta_values
    losses = criterion(outputs, labels)
    return sum(losses.values()), losses, auxiliary


def configure_crowd_loss(model):
    """Reattach the custom loss using serializable checkpoint configuration."""
    if getattr(model.config, 'crowd_policy', None) == POLICY:
        model.loss_function = crowd_detection_loss
    return model
