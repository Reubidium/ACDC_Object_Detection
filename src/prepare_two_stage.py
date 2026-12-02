"""Export the official BDD split and the ACDC recording split, without re-encoding images."""

import argparse
import json
import os
from pathlib import Path
import shutil
import math
import random
from collections import Counter

import yaml

from .data import (ACDC_ROOT, BDD100K_ROOT, CLASSES, CLASS_NAME_TO_ID, VALIDATION_RECORDINGS,
                   ACDCDetection, BDD100KDetection, acdc_box_to_yolo, check_acdc_recording_split,
                   check_acdc_train_counts, check_official_bdd_counts, split_acdc_records_by_recording)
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


def prepare_two_stage(output_root, bdd_root=BDD100K_ROOT, acdc_root=ACDC_ROOT, seed=8):
    """Export every labeled official BDD image and the ACDC recording split.

    BDD train is the official training file (about 69,863 labeled images of 70,000).
    BDD val is the official 10,000-image validation file. ACDC train/val come from
    holding out one recording per weather (1,246 / 354). ACDC test is the labeled
    official validation set (406).
    """
    output_root = Path(output_root).resolve()
    bdd_train = BDD100KDetection(bdd_root, "train", include_all_conditions=True)
    bdd_val = BDD100KDetection(bdd_root, "val", include_all_conditions=True)
    check_official_bdd_counts(len(bdd_train), len(bdd_val))
    train_ids = {Path(r["image_id"]).stem for r in bdd_train.records}
    val_ids = {Path(r["image_id"]).stem for r in bdd_val.records}
    if len(train_ids) != len(bdd_train) or len(val_ids) != len(bdd_val) or train_ids & val_ids:
        raise ValueError("BDD official splits contain duplicate or overlapping image IDs.")
    bdd_yaml = export_records(
        {"train": bdd_train.records, "val": bdd_val.records}, output_root / "BDD",
        {"source": "bdd", "root": str(Path(bdd_root).resolve()), "split": "official",
         "selection": "official", "seed": seed},
    )
    del bdd_train, bdd_val
    acdc_train = ACDCDetection(acdc_root, "train")
    acdc_test = ACDCDetection(acdc_root, "val")
    check_acdc_train_counts(acdc_train)
    train_records, val_records = split_acdc_records_by_recording(acdc_train.records)
    check_acdc_recording_split(train_records, val_records, acdc_test.records)
    acdc_yaml = export_records(
        {"train": train_records, "val": val_records, "test": acdc_test.records},
        output_root / "ACDC",
        {"source": "acdc", "root": str(Path(acdc_root).resolve()), "split": "recording",
         "validation_recordings": VALIDATION_RECORDINGS, "seed": seed},
    )
    print(f"BDD dataset: {bdd_yaml}\nACDC dataset: {acdc_yaml}", flush=True)
    return bdd_yaml, acdc_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "RTDETR_BDD_ACDC")
    parser.add_argument("--bdd-root", type=Path, default=BDD100K_ROOT)
    parser.add_argument("--acdc-root", type=Path, default=ACDC_ROOT)
    args = parser.parse_args()
    prepare_two_stage(args.output_dir, args.bdd_root, args.acdc_root)


if __name__ == "__main__":
    main()
