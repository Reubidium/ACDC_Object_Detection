"""Crowd masking gradients, baseline equivalence, and RT-DETR branch coverage."""

from copy import deepcopy
import unittest
import os

import torch
from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection
from transformers.loss.loss_rt_detr import RTDetrLoss
from PIL import Image
from transformers import RTDetrImageProcessor

from src.models.crowd_loss import CrowdAwareRTDetrLoss, configure_crowd_loss, POLICY
from src.models.rtdetr import DetectionCollator


class CrowdLossTests(unittest.TestCase):
    def setUp(self):
        self.config = RTDetrV2Config(num_labels=2, crowd_ioa_threshold=.5)
        self.criterion = CrowdAwareRTDetrLoss(self.config)
        self.target = dict(class_labels=torch.tensor([0]), boxes=torch.tensor([[.5, .5, .1, .1]]),
                           crowd_boxes=torch.tensor([[.1, .1, .9, .9]]), crowd_class_labels=torch.tensor([0]))
        self.indices = [(torch.tensor([0]), torch.tensor([0]))]
        self.outputs = dict(logits=torch.zeros(1, 3, 2, requires_grad=True),
                            pred_boxes=torch.tensor([[[.5, .5, .1, .1], [.5, .5, .2, .2], [.95, .95, .05, .05]]]))

    def test_only_unmatched_same_class_negative_is_masked(self):
        loss = self.criterion.loss_labels_vfl(self.outputs, [self.target], self.indices, 1)['loss_vfl']
        loss.backward()
        grad = self.outputs['logits'].grad[0]
        self.assertLess(grad[0, 0].item(), 0)  # Matched positive survives within crowd.
        self.assertGreater(grad[0, 1].item(), 0)
        self.assertEqual(grad[1, 0].item(), 0)  # Unmatched same-class crowd prediction ignored.
        self.assertGreater(grad[1, 1].item(), 0)  # Other class remains supervised.
        self.assertGreater(grad[2, 0].item(), 0)  # Outside crowd remains supervised.
        mask = self.criterion.ignore_mask(self.outputs, [self.target], self.indices)
        self.assertEqual(mask.sum().item(), 1)

    def test_no_crowds_is_identical_to_upstream(self):
        self.target['crowd_boxes'] = torch.empty(0, 4)
        upstream = RTDetrLoss(self.config)(self.outputs, [self.target])
        actual = self.criterion(self.outputs, [self.target])
        for key in upstream:
            torch.testing.assert_close(actual[key], upstream[key], rtol=0, atol=0)

    def test_crowd_only_and_empty_image_have_finite_loss(self):
        self.target.update(class_labels=torch.empty(0, dtype=torch.long), boxes=torch.empty(0, 4))
        for crowd in (True, False):
            if not crowd:
                self.target['crowd_boxes'] = torch.empty(0, 4)
            losses = self.criterion(self.outputs, [self.target])
            self.assertTrue(all(torch.isfinite(loss).item() for loss in losses.values()))

    def test_overlap_uses_predicted_area_and_threshold(self):
        # A small box fully inside a large crowd has IoA 1, despite tiny IoU.
        self.assertTrue(self.criterion.ignore_mask(self.outputs, [self.target], self.indices)[0, 1, 0])
        self.target['crowd_boxes'] = torch.tensor([[.4, .4, .49, .6]])  # 45% of query 1
        self.assertFalse(self.criterion.ignore_mask(self.outputs, [self.target], self.indices)[0, 1, 0])

    def test_auxiliary_encoder_and_denoising_branches_mask_negatives(self):
        outputs = dict(self.outputs)
        outputs['auxiliary_outputs'] = [dict(self.outputs), dict(self.outputs)]
        outputs['dn_auxiliary_outputs'] = [dict(self.outputs)]
        outputs['denoising_meta_values'] = dict(dn_positive_idx=[torch.tensor([0])], dn_num_group=1)
        losses = self.criterion(outputs, [self.target])
        baseline = RTDetrLoss(self.config)(outputs, [self.target])
        for key in ('loss_vfl', 'loss_vfl_aux_0', 'loss_vfl_aux_1', 'loss_vfl_dn_0'):
            self.assertLess(losses[key].item(), baseline[key].item())
        for key in losses:
            if 'bbox' in key or 'giou' in key:
                torch.testing.assert_close(losses[key], baseline[key], rtol=0, atol=0)

    def test_collator_transforms_crowds_separately(self):
        target = dict(image_id=1, width=100, height=50, has_annotations=True,
                      objects=[dict(id=1, category_id=24, name='person', bbox=[10, 5, 20, 10], area=200, iscrowd=1)])
        original = deepcopy(target)
        collator = DetectionCollator(RTDetrImageProcessor(size={'height': 128, 'width': 128}),
                                     training=True, flip_probability=1, crowd_aware=True)
        inputs, _ = collator([(Image.new('RGB', (100, 50)), target)])
        label = inputs['labels'][0]
        self.assertEqual(len(label['class_labels']), 0)
        torch.testing.assert_close(label['crowd_boxes'], torch.tensor([[.7, .1, .9, .3]]))
        self.assertEqual(label['crowd_class_labels'].tolist(), [0])
        self.assertEqual(target, original)

    def test_actual_small_model_forward_backward_and_config_reload(self):
        torch.set_num_threads(2)
        config = RTDetrV2Config(
            backbone_config={'model_type': 'rt_detr_resnet', 'embedding_size': 8,
                             'hidden_sizes': [8, 16, 32, 64], 'depths': [1, 1, 1, 1],
                             'layer_type': 'basic', 'out_features': ['stage2', 'stage3', 'stage4']},
            encoder_in_channels=[16, 32, 64], encoder_hidden_dim=32,
            decoder_in_channels=[32, 32, 32], d_model=32,
            encoder_attention_heads=4, decoder_attention_heads=4,
            encoder_ffn_dim=64, decoder_ffn_dim=64, decoder_layers=2,
            num_queries=5, num_denoising=4, num_labels=2,
            crowd_policy=POLICY, crowd_ioa_threshold=.5,
        )
        device = torch.device(os.environ.get('ACDC_TEST_DEVICE', 'cpu'))
        model = configure_crowd_loss(RTDetrV2ForObjectDetection(config)).to(device)
        model.train()
        labels = [{k: v.to(device) for k, v in self.target.items()} for _ in range(2)]
        result = model(pixel_values=torch.rand(2, 3, 64, 64, device=device), labels=labels)
        self.assertTrue(torch.isfinite(result.loss))
        result.loss.backward()
        self.assertTrue(any('dn_' in key for key in result.loss_dict))
        self.assertTrue(any('aux_' in key for key in result.loss_dict))
        restored = configure_crowd_loss(RTDetrV2ForObjectDetection(RTDetrV2Config.from_dict(model.config.to_dict())))
        restored.load_state_dict(model.state_dict())
        self.assertEqual(restored.loss_function, model.loss_function)
        self.assertEqual(restored.config.crowd_ioa_threshold, .5)


if __name__ == '__main__':
    unittest.main()
