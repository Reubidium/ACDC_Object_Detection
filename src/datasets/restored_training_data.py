"""Materialize frozen restoration once, before starting detector data loaders."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from PIL import Image
import yaml

from src.models.onerestore import checkpoint_path, load_restorer
from src.training.train_YOLO import select_training_device


def prepare_training_data(dataset_yaml, settings):
    spec = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    root = dataset_yaml.parent / spec.get("path", ".")
    device = select_training_device(settings["device"])
    print(f"Checking OneRestore checkpoint for {dataset_yaml.name} (device: {device})", flush=True)
    with checkpoint_path(settings).open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256")
    # Include the transform version and source inventory so changed exports get a fresh cache.
    digest.update(json.dumps(["rgb-png-v1", spec, str(device)], sort_keys=True).encode())
    samples = []
    for split in ("train", "val"):
        directory = root / spec[split]
        print(f"Scanning {split} images and labels in {directory}", flush=True)
        for image in sorted(directory.iterdir()):
            if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            label = root / "labels" / directory.name / (image.stem + ".txt")
            stat = image.stat()
            digest.update(json.dumps([split, image.name, stat.st_size, stat.st_mtime_ns]).encode())
            digest.update(label.read_bytes())
            samples.append((split, image, label))
            if len(samples) % 5000 == 0:
                print(f"Checked {len(samples):,} images and labels so far", flush=True)
    parent = root.parent / (root.name + "_restored")
    destination = parent / digest.hexdigest()
    dataset = destination / dataset_yaml.name
    if dataset.is_file():
        print(f"Reusing restored training data: {destination}")
        return dataset

    parent.mkdir(parents=True, exist_ok=True)
    print(f"Loading OneRestore on {device}", flush=True)
    restore = load_restorer(settings, device)
    print(f"Restoring {len(samples):,} training and validation images to {destination}")
    with tempfile.TemporaryDirectory(dir=parent) as temporary:
        stage = Path(temporary) / "dataset"
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (stage / kind / split).mkdir(parents=True)
        for count, (split, image, label) in enumerate(samples, start=1):
            output = stage / "images" / split / (image.stem + ".png")
            with Image.open(image) as source:
                restore(source.convert("RGB")).save(output, compress_level=1)
            shutil.copyfile(label, stage / "labels" / split / label.name)
            if count == 1 or count % 100 == 0 or count == len(samples):
                print(f"Restored {count:,}/{len(samples):,} images", flush=True)
        spec.pop("test", None)
        spec.update(path=str(destination), train="images/train", val="images/val")
        (stage / dataset_yaml.name).write_text(yaml.safe_dump(spec), encoding="utf-8")
        try:
            stage.rename(destination)
        except OSError:
            if not dataset.is_file():
                raise
    return dataset
