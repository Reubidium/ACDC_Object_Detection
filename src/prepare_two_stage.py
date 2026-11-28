"""Export BDD-only and ACDC-only datasets without re-encoding source images."""

import argparse
import json
import os
from pathlib import Path
import shutil
import math
import random
from collections import Counter
import hashlib

import yaml

from .data import (ACDC_ROOT, BDD100K_ROOT, CLASSES, CLASS_NAME_TO_ID, ACDCDetection,
                   BDD100KDetection, acdc_box_to_yolo, check_acdc_train_counts, split_pooled)
from .utils import PROJECT_ROOT


def export_records(splits, output_root, provenance):
    """Hard-link images on the same disk, otherwise copy; keep sources untouched."""
    output_root = Path(output_root).resolve()
    plan = dict(provenance, schema=1, names=CLASSES,
                images={split: len(records) for split, records in splits.items()})
    marker = output_root / "export_plan.json"
    if output_root.exists() and any(output_root.iterdir()):
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"Refusing to overwrite a different export in {output_root}.")
    output_root.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    for split, records in splits.items():
        images, labels = output_root / "images" / split, output_root / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        names = [Path(record["filename"]).with_suffix(Path(record["image_path"]).suffix).name for record in records]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate exported image names in {split}.")
        if {p.name for p in images.iterdir()} - set(names):
            raise ValueError(f"Unexpected images in {images}; use a new export directory.")
        for index, (record, name) in enumerate(zip(records, names, strict=True), 1):
            source = Path(record["image_path"]).resolve()
            destination = images / name
            if not destination.exists():
                try:
                    os.link(source, destination)
                except OSError:
                    shutil.copy2(source, destination)
            elif destination.stat().st_size != source.stat().st_size:
                raise ValueError(f"Existing image differs from source: {destination}")
            lines = []
            for obj in record["objects"]:
                box = acdc_box_to_yolo(obj["bbox"], record["width"], record["height"])
                lines.append(str(CLASS_NAME_TO_ID[obj["name"]]) + " " + " ".join(f"{v:.10f}" for v in box))
            label_path = labels / (Path(name).stem + ".txt")
            content = "\n".join(sorted(lines)) + ("\n" if lines else "")
            if not label_path.is_file() or label_path.read_text(encoding="utf-8") != content:
                label_path.write_text(content, encoding="utf-8")
            if index % 10000 == 0:
                print(f"{output_root.name} {split}: {index:,}/{len(records):,}", flush=True)
    description = {"path": ".", "train": "images/train", "val": "images/val",
                   "nc": len(CLASSES), "names": CLASSES}
    if "test" in splits:
        description["test"] = "images/test"
    dataset_yaml = output_root / "ACDC.yaml"
    dataset_yaml.write_text(yaml.safe_dump(description, sort_keys=False), encoding="utf-8")
    (output_root / "export_info.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return dataset_yaml


def select_bdd_records(records, count=40000, seed=8):
    """Reproducible weather quotas with a preference for rare-class images."""
    if not 0 < count <= len(records):
        raise ValueError("BDD selection count must be positive and no larger than the training split.")
    generator = random.Random(seed)
    priorities = []
    boosts = {'train': 8, 'rider': 4, 'motorcycle': 4, 'bicycle': 3, 'bus': 2}
    for record in sorted(records, key=lambda r: r['image_id']):
        classes = {obj['name'] for obj in record['objects']}
        weight = 1 + sum(boosts.get(name, 0) for name in classes)
        priority = math.log(max(generator.random(), 1e-12)) / weight
        priorities.append((priority, record))
    priorities.sort(key=lambda item: item[0], reverse=True)
    quotas = {'fog': min(sum(r['condition'] == 'fog' for r in records), count),
              'night': int(count * 0.35), 'rain': int(count * 0.125), 'snow': int(count * 0.125)}
    quotas['other'] = max(0, count - sum(quotas.values()))
    selected, remaining, counts = [], [], Counter()
    for _, record in priorities:
        condition = record['condition']
        if len(selected) < count and counts[condition] < quotas.get(condition, 0):
            selected.append(record)
            counts[condition] += 1
        else:
            remaining.append(record)
    # Sparse groups may not fill their quota; fill unused slots without duplicates.
    selected.extend(remaining[:count-len(selected)])
    return sorted(selected, key=lambda r: r['image_id'])


def prepare_two_stage(output_root, bdd_root=BDD100K_ROOT, acdc_root=ACDC_ROOT, seed=8, bdd_train_count=40000):
    output_root = Path(output_root).resolve()
    bdd_train = BDD100KDetection(bdd_root, "train", include_all_conditions=True)
    bdd_val = BDD100KDetection(bdd_root, "val", include_all_conditions=True)
    if len(bdd_train) != 70000 or len(bdd_val) != 10000:
        raise ValueError(f"Expected BDD 70,000 train / 10,000 val; found {len(bdd_train):,} / {len(bdd_val):,}.")
    train_ids = {Path(r["image_id"]).stem for r in bdd_train.records}
    val_ids = {Path(r["image_id"]).stem for r in bdd_val.records}
    if len(train_ids) != len(bdd_train) or len(val_ids) != len(bdd_val) or train_ids & val_ids:
        raise ValueError("BDD official splits contain duplicate or overlapping image IDs.")
    selected = select_bdd_records(bdd_train.records, bdd_train_count, seed)
    image_ids = [record['image_id'] for record in selected]
    digest = hashlib.sha256('\n'.join(image_ids).encode()).hexdigest()
    bdd_yaml = export_records({"train": selected, "val": bdd_val.records}, output_root / "BDD",
                              {"source": "bdd", "root": str(Path(bdd_root).resolve()), "split": "official",
                               "selection": "weather_rareclass_v1", "seed": seed, "selection_sha256": digest})
    manifest = {'algorithm': 'weather_rareclass_v1', 'seed': seed, 'count': len(selected),
                'sha256': digest, 'weather_counts': dict(Counter(r['condition'] for r in selected)),
                'class_image_counts': dict(Counter(name for r in selected for name in {o['name'] for o in r['objects']})),
                'image_ids': image_ids}
    (output_root / 'BDD' / 'selection.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    # Release the large BDD annotation lists before loading ACDC.
    del bdd_train, bdd_val
    acdc_train = ACDCDetection(acdc_root, "train")
    acdc_test = ACDCDetection(acdc_root, "val")
    check_acdc_train_counts(acdc_train)
    subsets = split_pooled([acdc_train], train_split=0.8, seed=seed)
    records = {split: [part.dataset.records[index] for part in subset.parts for index in part.indices]
               for split, subset in subsets.items()}
    records["test"] = acdc_test.records
    acdc_yaml = export_records(records, output_root / "ACDC",
                               {"source": "acdc", "root": str(Path(acdc_root).resolve()),
                                "seed": seed, "train_split": 0.8})
    print(f"BDD dataset: {bdd_yaml}\nACDC dataset: {acdc_yaml}", flush=True)
    return bdd_yaml, acdc_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "RTDETR_TWO_STAGE_40K")
    parser.add_argument("--bdd-train-count", type=int, default=40000)
    parser.add_argument("--bdd-root", type=Path, default=BDD100K_ROOT)
    parser.add_argument("--acdc-root", type=Path, default=ACDC_ROOT)
    args = parser.parse_args()
    prepare_two_stage(args.output_dir, args.bdd_root, args.acdc_root, bdd_train_count=args.bdd_train_count)


if __name__ == "__main__":
    main()
