"""Checks for COCO crowd handling, empty predictions, and weather subsets."""

import json
from pathlib import Path
import tempfile
import unittest

from src.data import CLASSES
from src.metrics import coco_metrics


class CocoMetricsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'annotations.json'
        ids = [24, 25, 26, 27, 28, 31, 32, 33]
        self.path.write_text(json.dumps(dict(
            images=[dict(id=1, width=100, height=100)],
            categories=[dict(id=i, name=n) for i, n in zip(ids, CLASSES)],
            annotations=[dict(id=1, image_id=1, category_id=24, bbox=[0, 0, 10, 10], area=100, iscrowd=0),
                         dict(id=2, image_id=1, category_id=24, bbox=[20, 20, 60, 60], area=3600, iscrowd=1)])))
        self.records = [dict(image_id=1, condition='fog')]

    def test_crowd_prediction_is_ignored_not_false_positive(self):
        predictions = [dict(image_id=1, category_id=24, bbox=[30, 30, 10, 10], score=.99),
                       dict(image_id=1, category_id=24, bbox=[0, 0, 10, 10], score=.9)]
        report = coco_metrics(self.path, predictions, self.records)
        self.assertAlmostEqual(report['overall']['map'], 1.0)
        self.assertAlmostEqual(report['fog']['per_class_ap']['person'], 1.0)
        self.assertIsNone(report['night']['map'])
        self.assertEqual(report['with_crowd']['images'], 1)
        self.assertAlmostEqual(report['with_crowd']['map'], 1.0)
        self.assertEqual(report['without_crowd']['images'], 0)
        self.assertIsNone(report['overall']['per_class_ap']['car'])

    def test_empty_predictions_score_zero(self):
        report = coco_metrics(self.path, [], self.records)
        self.assertEqual(report['overall']['map'], 0.0)


if __name__ == '__main__':
    unittest.main()
