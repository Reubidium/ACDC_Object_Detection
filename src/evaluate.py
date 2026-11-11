"""Evaluate a fine-tuned checkpoint, or export unlabeled test predictions."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data import ACDCDetection, CLASSES
from src.metrics import coco_metrics
from src.models.rtdetr import DetectionCollator, build_model, move_inputs
from src.utils import get_device, load_config, write_json


def make_dataset(config, split):
    return ACDCDetection(config['data']['root'], split,
                         image_root=config['data']['image_root'])


def predict(model, processor, dataset, device, batch_size=2, num_workers=0):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=DetectionCollator(processor))
    base = dataset.dataset if hasattr(dataset, 'dataset') else dataset
    category_ids = {c['name']: c['id'] for c in base.categories}
    predictions, records = [], []
    model.eval()
    with torch.inference_mode():
        for batch_index, (inputs, targets) in enumerate(loader):
            outputs = model(**move_inputs(inputs, device))
            sizes = torch.tensor([[t['height'], t['width']] for t in targets], device=device)
            results = processor.post_process_object_detection(outputs, target_sizes=sizes, threshold=0.0)
            for result, target in zip(results, targets):
                records.append(target)
                for box, score, label in zip(result['boxes'].cpu().tolist(),
                                             result['scores'].cpu().tolist(),
                                             result['labels'].cpu().tolist()):
                    x1, y1, x2, y2 = box
                    x1, x2 = [min(max(x, 0.0), target['width']) for x in (x1, x2)]
                    y1, y2 = [min(max(y, 0.0), target['height']) for y in (y1, y2)]
                    if x2 <= x1 or y2 <= y1:
                        continue
                    predictions.append(dict(image_id=target['image_id'],
                                            category_id=category_ids[CLASSES[label]],
                                            bbox=[x1, y1, x2 - x1, y2 - y1], score=score))
            if (batch_index + 1) % 25 == 0:
                print(f'Evaluated {len(records)}/{len(dataset)} images', flush=True)
    return predictions, records


def evaluate(model, processor, dataset, device, batch_size=2, num_workers=0):
    predictions, records = predict(model, processor, dataset, device, batch_size, num_workers)
    base = dataset.dataset if hasattr(dataset, 'dataset') else dataset
    if not base.has_annotations:
        raise ValueError('Official test images have no public labels; export predictions instead.')
    return coco_metrics(base.annotation_path, predictions, records), predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/rtdetr.yaml')
    parser.add_argument('--checkpoint', required=True, help='Saved best or last model directory')
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--device', default=None)
    parser.add_argument('--output', required=True, help='New directory for predictions and metrics')
    args = parser.parse_args()
    config = load_config(args.config)
    device = get_device(args.device or config['training']['device'])
    dataset = make_dataset(config, args.split)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    model, processor = build_model(config, checkpoint=args.checkpoint)
    model.to(device)
    predictions, records = predict(model, processor, dataset, device,
                                   config['training']['batch_size'], config['training']['num_workers'])
    write_json(output / 'predictions.json', predictions)
    if dataset.has_annotations:
        metrics = coco_metrics(dataset.annotation_path, predictions, records)
        write_json(output / 'metrics.json', metrics)
        print(metrics['overall'])
    else:
        print(f'Exported predictions for {len(records)} test images. No test metrics: labels are withheld.')


if __name__ == '__main__':
    main()
