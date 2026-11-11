"""RT-DETR input conversion and checkpoint compatibility checks."""

from copy import deepcopy
import unittest

from PIL import Image
from transformers import RTDetrImageProcessor

from src.models.rtdetr import DetectionCollator


class RTDetrAdapterTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new('RGB', (100, 50))
        self.target = dict(image_id=7, width=100, height=50, has_annotations=True,
            objects=[dict(id=1, category_id=26, name='car', bbox=[10, 5, 20, 10], area=150, iscrowd=0),
                     dict(id=2, category_id=24, name='person', bbox=[50, 5, 20, 30], area=400, iscrowd=1)])
        self.processor = RTDetrImageProcessor(size={'height': 128, 'width': 128})

    def test_class_mapping_box_conversion_and_preserved_crowds(self):
        original = deepcopy(self.target)
        inputs, targets = DetectionCollator(self.processor, training=True)([(self.image, self.target)])
        self.assertEqual(tuple(inputs['pixel_values'].shape), (1, 3, 128, 128))
        label = inputs['labels'][0]
        self.assertEqual(label['class_labels'].tolist(), [2])  # car, original category 26
        for actual, expected in zip(label['boxes'][0].tolist(), [.2, .2, .2, .2]):
            self.assertAlmostEqual(actual, expected, places=5)
        self.assertEqual(len(targets[0]['objects']), 2)
        self.assertEqual(targets[0]['objects'][1]['iscrowd'], 1)
        self.assertEqual(self.target, original)

    def test_flip_changes_boxes_without_mutating_source(self):
        _, targets = DetectionCollator(self.processor, training=True, flip_probability=1)([(self.image, self.target)])
        self.assertEqual(targets[0]['objects'][0]['bbox'], [70, 5, 20, 10])
        self.assertEqual(self.target['objects'][0]['bbox'], [10, 5, 20, 10])

    def test_unlabeled_inference_and_training_rejection(self):
        self.target.update(has_annotations=False, objects=[])
        inputs, _ = DetectionCollator(self.processor)([(self.image, self.target)])
        self.assertNotIn('labels', inputs)
        with self.assertRaisesRegex(ValueError, 'Unlabeled'):
            DetectionCollator(self.processor, training=True)([(self.image, self.target)])

    def test_empty_labeled_image(self):
        self.target['objects'] = []
        inputs, _ = DetectionCollator(self.processor, training=True)([(self.image, self.target)])
        self.assertEqual(tuple(inputs['labels'][0]['boxes'].shape), (0, 4))


if __name__ == '__main__':
    unittest.main()
