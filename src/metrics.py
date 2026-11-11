"""COCO bbox evaluation with original category IDs, area, and crowd flags."""

from contextlib import redirect_stdout
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.data import CLASSES, CONDITIONS


def coco_metrics(annotation_path, predictions, records):
    """Evaluate only supplied images, overall and by weather, using original GT."""
    with redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(annotation_path))
        if predictions:
            detections = ground_truth.loadRes(predictions)
        else:
            detections = COCO()
            detections.dataset = dict(images=ground_truth.dataset['images'],
                                      categories=ground_truth.dataset['categories'],
                                      annotations=[])
            detections.createIndex()
    category_by_name = {c['name']: c['id'] for c in ground_truth.dataset['categories']}
    category_ids = [category_by_name[name] for name in CLASSES]
    crowd_image_ids = {ann['image_id'] for ann in ground_truth.dataset['annotations']
                       if ann.get('iscrowd', 0)}
    groups = {'overall': [r['image_id'] for r in records]}
    groups.update({c: [r['image_id'] for r in records if r['condition'] == c] for c in CONDITIONS})
    groups['with_crowd'] = [r['image_id'] for r in records if r['image_id'] in crowd_image_ids]
    groups['without_crowd'] = [r['image_id'] for r in records if r['image_id'] not in crowd_image_ids]
    report = {}
    for condition, ids in groups.items():
        if not ids:
            report[condition] = {'images': 0, 'map': None, 'map_50': None, 'per_class_ap': {}}
            continue
        evaluator = COCOeval(ground_truth, detections, 'bbox')
        evaluator.params.imgIds = ids
        evaluator.params.catIds = category_ids
        with redirect_stdout(io.StringIO()):
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        stats = evaluator.stats
        result = {'images': len(ids)}
        for name, value in zip(('map', 'map_50', 'map_75', 'map_small', 'map_medium', 'map_large'), stats[:6]):
            result[name] = float(value) if value >= 0 else None
        result['per_class_ap'] = {}
        # COCOeval sorts category IDs; use its resulting order rather than model order.
        for name in CLASSES:
            index = list(evaluator.params.catIds).index(category_by_name[name])
            precision = evaluator.eval['precision'][:, :, index, 0, -1]
            valid = precision[precision >= 0]
            result['per_class_ap'][name] = float(np.mean(valid)) if valid.size else None
        report[condition] = result
    return report
