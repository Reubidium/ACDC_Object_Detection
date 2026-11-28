"""ACDC data pipeline.

* ``ACDCDetection`` reads and validates the official ACDC images and annotations.
* ``BDD100KDetection`` optionally adds adverse-condition BDD100K images to train/val.
* ``prepare_dataset`` exports the project's train/val/test splits in YOLO format.
* ``RTDetrDataset`` reads that export for the RT-DETR (ViT) baseline.

Run ``python -m src.data`` to create the YOLO export under ``data/ACDC_YOLO``, or
``python -m src.data --bdd100k`` to include BDD100K from ``data/BDD100K``.
"""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import shutil

from PIL import Image, ImageOps
import yaml

from .utils import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLASSES = ["person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
CONDITIONS = ("fog", "night", "rain", "snow")
ACDC_CLASSES = CLASSES
ACDC_WEATHERS = CONDITIONS

ACDC_ROOT = PROJECT_ROOT / "data" / "ACDC"
YOLO_DATASET_PATH = PROJECT_ROOT / "data" / "ACDC_YOLO"
CLASS_NAME_TO_ID = {class_name: class_id for class_id, class_name in enumerate(CLASSES)}


def build_dataset_yaml(output_root=None):
    """Ultralytics dataset description for an export under ``output_root``."""
    return {
        "path": str(Path(output_root or YOLO_DATASET_PATH).resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASSES),
        "names": CLASSES,
    }


ACDC_YAML = build_dataset_yaml()

NUM_IMAGES_PER_WEATHER = 400


# ---------------------------------------------------------------------------
# Reading the official ACDC annotations
# ---------------------------------------------------------------------------


class ACDCDetection:
    """Read one official labeled split: image_set='train' or image_set='val'.

    Validates image paths, classes, and bounding boxes. Loads each RGB image and
    its annotations.
    """

    def __init__(self, root, image_set="train"):
        # Check for valid image set argument
        if image_set not in ("train", "val"):
            raise ValueError("Use image_set='train' or 'val'; official test has no public labels.")

        # Check for the expected JSON file in the root directory or its subfolders.
        root = Path(root).expanduser().resolve()
        filename = f"instancesonly_{image_set}_gt_detection.json"
        matches = [p for p in root.rglob(filename)
                   if not any(part.endswith("_ref") for part in p.parts)]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one {filename} under {root}; found {len(matches)}. "
                "Extract gt_detection_trainval.zip here. JSONs containing "
                "'_gt_ref_detection' label different, normal reference images; do not rename them."
            )

        # If no errors so far, "instancesonly_train_gt_detection.json" or "instancesonly_val_gt_detection.json" should exist
        # Check that the number of images matches the official counts: 1600 for train, 406 for val
        with matches[0].open() as annotation_file:
            data = json.load(annotation_file)
        expected_count = 1600 if image_set == "train" else 406
        if len(data["images"]) != expected_count:
            raise ValueError(f"Official {image_set} needs {expected_count} labeled images.")

        # Check that the eight ACDC classes are present and unique
        categories = {category["id"]: category["name"] for category in data["categories"]}
        if (len(categories) != len(data["categories"]) or len(categories) != len(CLASSES) or set(categories.values()) != set(CLASSES)):
            raise ValueError(f"Expected the eight ACDC classes: {CLASSES}")

        # Build temporary lookup of image filenames to their full paths and weather conditions
        # so that the program does not need to keep recursively searching the disk for each image
        image_index = defaultdict(list)

        image_folder = root / "rgb_anon"
        image_paths = sorted(image_folder.rglob("*_rgb_anon.png"))

        for path in image_paths:
            path_parts = path.relative_to(root).parts

            # Skip images inside reference folders
            reference_folder_found = False
            for part in path_parts:
                if part.endswith("_ref"):
                    reference_folder_found = True
                    break
            if reference_folder_found:
                continue

            # Find the weather conditions mentioned in the path
            matching_weather = []
            for condition in CONDITIONS:
                if condition in path_parts:
                    matching_weather.append(condition)
            if len(matching_weather) != 1:      # The path must identify exactly one weather condition.
                continue
            weather_name = matching_weather[0]

            # Find the dataset splits mentioned in the path
            matching_splits = []
            for split_name in ["train", "val", "test"]:
                if split_name in path_parts:
                    matching_splits.append(split_name)
            if matching_splits != [image_set]:  # Keep only paths identifying exactly the requested split.
                continue

            # Store the accepted image's location and weather
            filename = path.name
            full_path = path.resolve()
            image_information = (full_path, weather_name)
            image_index[filename].append(image_information)

        # Build one record per image, then attach its annotations by image ID.
        self.records = []
        self.skipped_boxes = 0
        records_by_id = {}
        used_paths = set()
        for image in data["images"]:
            image_id = image["id"]
            width, height = image["width"], image["height"]

            # IDs must uniquely identify images, and dimensions must be usable
            if type(image_id) is not int or image_id in records_by_id:
                raise ValueError(f"Invalid or duplicate image ID: {image_id!r}")
            if any(type(value) is not int or value <= 0 for value in (width, height)):
                raise ValueError(f"Invalid image dimensions for image {image_id}.")

            # Match the JSON filename to an extracted image without allowing
            # absolute paths or parent-directory traversal.
            relative = Path(str(image["file_name"]).replace("\\", "/"))
            if relative.is_absolute() or ".." in relative.parts or not relative.name:
                raise ValueError(f"Expected a relative image filename: {image['file_name']}")
            # Find every image with the filename given in the JSON.
            filename_matches = image_index[relative.name]

            # Determine which path components the JSON provides.
            annotation_parts = relative.parts
            number_of_parts = len(annotation_parts)

            path_matches = []

            for candidate in filename_matches:
                candidate_path, weather_name = candidate

                # Take the same number of components from the end of this full path.
                candidate_ending = candidate_path.parts[-number_of_parts:]

                if candidate_ending == annotation_parts:
                    path_matches.append(candidate)

            candidates = path_matches
            if len(candidates) != 1:
                raise FileNotFoundError(
                    f"Expected one {image['file_name']} in rgb_anon/{image_set}; "
                    f"found {len(candidates)}. Extract the adverse-condition images."
                )

            source, condition = candidates[0]
            # A source image must not be assigned to multiple JSON entries
            if source in used_paths:
                raise ValueError(f"An image occurs more than once: {source}")
            used_paths.add(source)

            # Create a record for this image and store it
            target = dict(
                image_path=str(source),
                filename=f"{condition}_{image_set}_{image_id:06d}_{source.stem}.png",
                image_id=image_id, condition=condition, source_split=image_set,
                width=width, height=height, objects=[],
            )
            self.records.append(target)
            records_by_id[image_id] = target

        # Attach annotations to their images, rejecting malformed boxes and ignored/crowd boxes
        for annotation in data["annotations"]:
            image_id, category_id = annotation["image_id"], annotation["category_id"]

            # Check that the annotation references a known image and category ID
            if image_id not in records_by_id or category_id not in categories:
                raise ValueError("An annotation references an unknown image or category ID.")

            target = records_by_id[image_id]
            box = annotation["bbox"]

            # Reject malformed boxes and coordinates outside the image bounds.
            if (not isinstance(box, (list, tuple)) or len(box) != 4
                    or any(type(value) not in (int, float) or not math.isfinite(value)
                           for value in box)):
                raise ValueError(f"Invalid box for image {image_id}: {box}")
            left, top, width, height = box
            if (min(left, top) < 0 or min(width, height) <= 0
                    or left + width > target["width"] or top + height > target["height"]):
                raise ValueError(f"Box falls outside image {image_id}: {box}")

            # Reject boxes marked as "ignore" or "iscrowd" in the JSON
            if annotation.get("iscrowd", 0) or annotation.get("ignore", 0):
                self.skipped_boxes += 1
                continue

            # Store valid, non-ignored boxes as named objects on their image.
            target["objects"].append(dict(name=categories[category_id], bbox=list(box)))

    def __len__(self):
        """Return len(dataset)"""
        return len(self.records)

    def __getitem__(self, index):
        """Return one (RGB image, target dictionary)"""
        target = self.records[index]
        with Image.open(target["image_path"]) as opened:
            if opened.size != (target["width"], target["height"]):
                raise ValueError(f"Image dimensions differ from JSON: {target['image_path']}")
            image = opened.convert("RGB")
        return image, target


# ---------------------------------------------------------------------------
# Optional extra data: BDD100K (adverse-condition driving images)
# ---------------------------------------------------------------------------

BDD100K_ROOT = PROJECT_ROOT / "data" / "BDD100K"
BDD100K_IMAGE_SIZE = (1280, 720)

# BDD100K category names (old and det_20 releases) -> ACDC class names.
# Traffic lights and signs have no ACDC counterpart and are dropped.
BDD100K_CLASS_MAP = {
    "person": "person", "pedestrian": "person",
    "rider": "rider",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "train": "train",
    "motor": "motorcycle", "motorcycle": "motorcycle",
    "bike": "bicycle", "bicycle": "bicycle",
}
BDD100K_WEATHER_TO_CONDITION = {"foggy": "fog", "rainy": "rain", "snowy": "snow"}


def bdd100k_condition(attributes):
    """Map BDD100K weather/time-of-day attributes to an ACDC condition, or None.

    Fog, rain and snow take priority; any other night image counts as ACDC's "night".
    """
    attributes = attributes or {}
    condition = BDD100K_WEATHER_TO_CONDITION.get(attributes.get("weather"))
    if condition is None and attributes.get("timeofday") == "night":
        condition = "night"
    return condition


def bdd100k_objects(labels, width, height, acdc_only=True):
    """Convert BDD100K labels to ACDC-style objects.

    Returns ``(objects, skipped)``. With ``acdc_only`` (the default) only classes shared with ACDC
    are kept; otherwise every box, including traffic lights and signs, is kept under its BDD100K
    name. Crowd boxes and boxes smaller than one pixel (after clipping to the image) are skipped
    and counted.
    """
    objects, skipped = [], 0
    for label in labels:
        category = label.get("category")
        class_name = BDD100K_CLASS_MAP.get(category) or (None if acdc_only else category)
        box = label.get("box2d")
        if class_name is None or box is None:
            continue
        if (label.get("attributes") or {}).get("crowd"):
            skipped += 1
            continue
        left, top = max(0.0, box["x1"]), max(0.0, box["y1"])
        right, bottom = min(float(width), box["x2"]), min(float(height), box["y2"])
        if right - left < 1 or bottom - top < 1:
            skipped += 1
            continue
        objects.append(dict(name=class_name, bbox=[left, top, right - left, bottom - top]))
    return objects, skipped


class BDD100KDetection:
    """Read adverse-condition images and 2D box labels from one BDD100K split.

    Expects the official download extracted under ``root``, with the images in
    ``images/100k/<split>/`` (or ``100k/<split>/``) and the detection labels in
    ``det_<split>.json``, ``bdd100k_labels_images_<split>.json``, or one JSON per image
    in a ``<split>`` folder (see ``_find_label_file``). Only the classes shared with
    ACDC are kept, and images default to fog/rain/snow/night. Pass
    ``include_all_conditions=True`` for BDD pretraining, including daytime/clear
    and negative images. Provides the same
    ``records`` / ``__getitem__`` interface as ``ACDCDetection``.
    """

    def __init__(self, root, image_set="train", max_per_condition=None, seed=8, include_all_conditions=False):
        if image_set not in ("train", "val"):
            raise ValueError("Use image_set='train' or 'val'; BDD100K test has no public labels.")

        root = Path(root).expanduser().resolve()
        entries, label_path = self.load_split_entries(root, image_set)

        conditions = (*CONDITIONS, "other") if include_all_conditions else CONDITIONS
        by_condition = {condition: [] for condition in conditions}
        for entry in entries:
            condition = bdd100k_condition(entry.get("attributes"))
            if condition is None and include_all_conditions:
                condition = "other"
            if condition is not None and "labels" in entry and entry.get("name"):
                by_condition[condition].append(entry)

        # Seeded sample per condition, starting from a sorted list for reproducibility.
        random_generator = random.Random(f"{seed}-bdd100k-{image_set}")
        self.records = []
        self.skipped_boxes = 0
        self.available_per_condition = {}
        image_index = None
        for condition in conditions:
            selected = sorted(by_condition[condition], key=lambda entry: entry["name"])
            self.available_per_condition[condition] = len(selected)
            random_generator.shuffle(selected)
            if max_per_condition:
                selected = selected[:max_per_condition]
            for entry in sorted(selected, key=lambda entry: entry["name"]):
                image_path = self._image_path(root, image_set, entry["name"])
                if image_path is None:
                    if image_index is None:
                        image_index = self._index_images(root, image_set)
                    image_path = image_index.get(Path(entry["name"]).name)
                if image_path is None:
                    raise FileNotFoundError(
                        f"Image {entry['name']} listed in {label_path.name} was not found under "
                        f"{root / 'images'}. Extract the BDD100K 100k images here."
                    )
                width, height = BDD100K_IMAGE_SIZE
                self.records.append(dict(
                    image_path=str(image_path),
                    filename=f"{condition}_bdd_{image_set}_{Path(entry['name']).stem}.png",
                    image_id=entry["name"], condition=condition, source_split=image_set,
                    width=width, height=height, convert_to_png=True,
                    objects=self._objects(entry["labels"], width, height),
                ))

    @staticmethod
    def _find_label_file(root, image_set):
        """Locate the labels for a split: a combined JSON file, or a folder of per-image JSONs.

        Accepted layouts, in order of preference: ``det_<split>.json`` (Detection 2020),
        ``bdd100k_labels_images_<split>.json`` (2018, one file), ``bdd100k_boxes_<split>.json``
        (the cache this class writes), or a folder named ``<split>`` holding one ``<image>.json``
        per image (the 2018 "Labels" archive, which extracts to ``100k/<split>/``).
        """
        names = (
            f"det_{image_set}.json",
            f"bdd100k_labels_images_{image_set}.json",
            BDD100KDetection.cache_name(image_set),
        )
        for name in names:
            matches = sorted(root.rglob(name))
            if len(matches) > 1:
                raise FileNotFoundError(f"Found {len(matches)} copies of {name} under {root}; keep only one.")
            if matches:
                return matches[0]

        folders = [
            Path(directory)
            for directory, _, files in os.walk(root)
            if Path(directory).name == image_set and any(name.endswith(".json") for name in files)
        ]
        if len(folders) != 1:
            raise FileNotFoundError(
                f"Expected one of {' / '.join(names[:2])} (or a folder '{image_set}' of per-image .json files) "
                f"under {root}; found {len(folders)}. Extract the BDD100K images and detection labels there."
            )
        return folders[0]

    @staticmethod
    def cache_name(image_set):
        return f"bdd100k_boxes_{image_set}.json"

    @staticmethod
    def load_entries(label_path, cache_path=None):
        """Read labels into one list of ``{"name", "attributes", "labels"}`` entries.

        Reading tens of thousands of per-image JSON files is slow, so for a folder of them the result
        is written once to ``cache_path`` (2D boxes of every class, no lane/area polygons). Delete
        that file to rebuild it.
        """
        label_path = Path(label_path)
        if label_path.is_dir():
            from concurrent.futures import ThreadPoolExecutor

            def read_one(path):
                data = json.loads(path.read_text(encoding="utf-8"))
                frames = data.get("frames") or []
                objects = frames[0].get("objects", []) if frames else []
                return {
                    "name": data.get("name", path.stem),
                    "attributes": data.get("attributes"),
                    "labels": [
                        {key: obj[key] for key in ("category", "box2d", "attributes") if key in obj}
                        for obj in objects
                        if obj.get("box2d") is not None
                    ],
                }

            paths = sorted(label_path.glob("*.json"))
            print(f"Reading {len(paths):,} per-image BDD100K label files from {label_path} (first time only)...")
            with ThreadPoolExecutor(max_workers=16) as pool:
                entries = list(pool.map(read_one, paths))
            if cache_path is not None:
                temporary = Path(f"{cache_path}.tmp")
                temporary.write_text(json.dumps(entries), encoding="utf-8")
                temporary.replace(cache_path)
                print(f"Saved a boxes-only copy to {cache_path}")
            return entries

        with label_path.open() as label_file:
            entries = json.load(label_file)
        if not isinstance(entries, list):
            raise ValueError(f"{label_path} must contain a list of labeled images.")
        return entries

    @classmethod
    def load_split_entries(cls, root, image_set):
        """Find and read the labels of one split under ``root``; returns ``(entries, label_path)``."""
        root = Path(root).expanduser().resolve()
        label_path = cls._find_label_file(root, image_set)
        return cls.load_entries(label_path, root / cls.cache_name(image_set)), label_path

    @staticmethod
    def _image_path(root, image_set, name):
        for candidate in (
            root / "100k" / image_set / name,
            root / "100k" / image_set / f"{name}.jpg",
            root / "images" / "100k" / image_set / name,
            root / "bdd100k" / "images" / "100k" / image_set / name,
            root / "images" / "100k" / image_set / f"{name}.jpg",
            root / "bdd100k" / "images" / "100k" / image_set / f"{name}.jpg",
        ):
            if candidate.is_file():
                return candidate
        return None

    @staticmethod
    def _index_images(root, image_set):
        """Fallback for other folder layouts: find every JPG inside a folder named after the split."""
        return {
            path.name: path
            for path in root.rglob("*.jpg")
            if image_set in path.parent.parts
        }

    def _objects(self, labels, width, height):
        objects, skipped = bdd100k_objects(labels, width, height)
        self.skipped_boxes += skipped
        return objects

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        target = self.records[index]
        with Image.open(target["image_path"]) as opened:
            if opened.size != (target["width"], target["height"]):
                raise ValueError(f"Unexpected BDD100K image size {opened.size}: {target['image_path']}")
            image = opened.convert("RGB")
        return image, target


class ConcatSubset:
    """Several dataset subsets treated as one split, in order."""

    def __init__(self, parts):
        self.parts = list(parts)

    def __len__(self):
        return sum(len(part) for part in self.parts)

    def __iter__(self):
        for part in self.parts:
            for index in range(len(part)):
                yield part[index]


def subset_filenames(subset):
    """Exported image filenames of a Subset-like object or a ConcatSubset."""
    parts = getattr(subset, "parts", None)
    if parts is not None:
        return [name for part in parts for name in subset_filenames(part)]
    return [subset.dataset.records[index]["filename"] for index in subset.indices]


# ---------------------------------------------------------------------------
# Exporting the YOLO-format dataset
# ---------------------------------------------------------------------------


def get_image_path_and_id(dataset, image_index):
    record = dataset.records[image_index]
    return record["image_path"], record["image_id"]


def check_acdc_train_counts(acdc_train_dataset):
    """The official ACDC train split must hold 400 images for each weather condition."""
    for weather in CONDITIONS:
        found = sum(record["condition"] == weather for record in acdc_train_dataset.records)
        if found != NUM_IMAGES_PER_WEATHER:
            raise ValueError(f"Expected {NUM_IMAGES_PER_WEATHER} official training images for {weather}.")


def split_pooled(datasets, train_split, seed):
    """Pool the records of several datasets and split them into train and val.

    Each weather condition of each dataset is split on its own (``train_split`` of its images go to
    train), so both splits keep the same weather mix and the same ACDC/BDD100K mix.
    The order is made reproducible by sorting on the unique export filename before the seeded
    shuffle. Returns ``{"train": ConcatSubset, "val": ConcatSubset}``.
    """
    from torch.utils.data import Subset

    pooled = [
        (dataset_number, index, record)
        for dataset_number, dataset in enumerate(datasets)
        for index, record in enumerate(dataset.records)
    ]
    chosen = {"train": [[] for _ in datasets], "val": [[] for _ in datasets]}
    random_generator = random.Random(seed)

    for condition in CONDITIONS:
        for source_number in range(len(datasets)):
            group = sorted(
                (item for item in pooled if item[2]["condition"] == condition and item[0] == source_number),
                key=lambda item: item[2]["filename"],
            )
            random_generator.shuffle(group)
            training_count = int(train_split * len(group))
            for position, (dataset_number, index, _) in enumerate(group):
                split_name = "train" if position < training_count else "val"
                chosen[split_name][dataset_number].append(index)

    return {
        split_name: ConcatSubset([
            Subset(dataset, sorted(indexes)) for dataset, indexes in zip(datasets, per_dataset)
        ])
        for split_name, per_dataset in chosen.items()
    }


def split_summary(subsets):
    """Counts per split, condition and source (ACDC or BDD100K), for printing and export_info.json."""
    summary = {}
    for split_name, subset in subsets.items():
        counts = {condition: {"acdc": 0, "bdd100k": 0} for condition in CONDITIONS}
        for filename in subset_filenames(subset):
            condition = filename.split("_", 1)[0]
            counts[condition]["bdd100k" if "_bdd_" in filename else "acdc"] += 1
        summary[split_name] = counts
    return summary


def print_split_summary(summary):
    total = sum(sum(source.values()) for counts in summary.values() for source in counts.values())
    header = f"{'split':<7}{'condition':<11}{'ACDC':>8}{'BDD100K':>10}{'total':>9}"
    print("\n" + header + "\n" + "-" * len(header))
    for split_name, counts in summary.items():
        for condition, source in counts.items():
            print(f"{split_name:<7}{condition:<11}{source['acdc']:>8,}{source['bdd100k']:>10,}{sum(source.values()):>9,}")
        acdc = sum(source["acdc"] for source in counts.values())
        bdd = sum(source["bdd100k"] for source in counts.values())
        print(f"{split_name:<7}{'TOTAL':<11}{acdc:>8,}{bdd:>10,}{acdc + bdd:>9,}   ({(acdc + bdd) / total:.1%} of all images)")
        print("-" * len(header))
    train_and_val = sum(sum(s.values()) for name in ("train", "val") for s in summary[name].values())
    train_only = sum(sum(s.values()) for s in summary["train"].values())
    print(f"Train / val share of the training pool: {train_only / train_and_val:.1%} / {1 - train_only / train_and_val:.1%}")


def read_setting(config, name, default):
    """Read a configuration value and print whether it came from the file or a default."""
    value = config.get(name, default)
    source = "config file" if name in config else "default; no config value loaded"
    print(f"Using {name} = {value} ({source})")
    return value


def read_preprocessing_settings(config_path=DEFAULT_CONFIG_PATH):
    """Read preparation settings and print the values used for this dataset."""
    config = load_config(config_path)
    shared = config.get("shared", {})
    if not isinstance(shared, dict):
        raise ValueError(f"The shared settings in {config_path} must be a mapping.")
    settings = {
        "seed": read_setting(shared, "seed", default=8),
        "train_split": read_setting(shared, "train_split", default=0.8),
    }
    settings["val_split"] = 1.0 - settings["train_split"]
    print(f"Using val_split = {settings['val_split']:.2f} (derived from train_split)")
    return settings


def validate_existing_yolo_split_files(split_name_subset_dictionary, output_root=None):
    """Check current exported files against the expected split contents before copying"""
    output_root = Path(output_root or YOLO_DATASET_PATH)
    # Check every split before copying anything. Old exports must match this split
    for split_name, subset in split_name_subset_dictionary.items():
        expected_image_names = set(subset_filenames(subset))
        expected_label_names = {
            f"{Path(name).stem}.txt" for name in expected_image_names
        }

        for folder_name, expected_names in (
            ("images", expected_image_names),
            ("labels", expected_label_names),
        ):
            output_dir = output_root / folder_name / split_name
            existing_names = set()
            if output_dir.is_dir():
                existing_names = {
                    path.name for path in output_dir.iterdir()
                    if path.is_file() and not path.name.startswith(".")
                }
            if existing_names - expected_names:
                raise ValueError(
                    f"Export stopped: {output_dir} contains files that do not belong "
                    f"to the current '{split_name}' split. "
                    "Export to a new folder with --output-dir (and pass its ACDC.yaml to "
                    "src.train with --dataset-yaml), or delete the old export."
                )


def acdc_box_to_yolo(box, image_width, image_height):
    """Convert an ACDC [left, top, width, height] pixel box to normalized YOLO format."""
    left, top, width, height = box
    x_center = (left + width / 2) / image_width
    y_center = (top + height / 2) / image_height
    box_width = width / image_width
    box_height = height / image_height
    return x_center, y_center, box_width, box_height


def get_YOLO_labels(image, objects):
    image_width, image_height = image.size
    yolo_labels = []

    for obj in objects:
        class_name = obj["name"]
        class_id = CLASS_NAME_TO_ID[class_name]
        x_center, y_center, box_width, box_height = acdc_box_to_yolo(
            obj["bbox"],
            image_width,
            image_height,
        )
        yolo_labels.append(f"{class_id} {x_center:.10f} {y_center:.10f} {box_width:.10f} {box_height:.10f}")

    return sorted(yolo_labels)


def create_yolo_dataset(split_name_subset_dictionary, output_root=None):
    output_root = Path(output_root or YOLO_DATASET_PATH)
    for split_name, subset in split_name_subset_dictionary.items():
        image_output_dir = output_root / "images" / split_name
        label_output_dir = output_root / "labels" / split_name
        image_output_dir.mkdir(parents=True, exist_ok=True)
        label_output_dir.mkdir(parents=True, exist_ok=True)

        for image, target in subset:
            # Get image and save it to the appropriate directory
            image_filename = target["filename"]
            if target.get("convert_to_png"):
                image.save(image_output_dir / image_filename, format="PNG")  # e.g. BDD100K JPEGs
            else:
                shutil.copy2(target["image_path"], image_output_dir / image_filename)

            # Get YOLO labels, write them to a text file, save it to the appropriate directory
            yolo_labels = get_YOLO_labels(image, target["objects"])
            label_path = label_output_dir / f"{Path(image_filename).stem}.txt"
            label_text = "\n".join(yolo_labels) + ("\n" if yolo_labels else "")
            label_path.write_text(label_text, encoding="utf-8")


def prepare_dataset(
    config_path=DEFAULT_CONFIG_PATH,
    output_root=None,
    bdd100k_root=None,
    bdd_train_per_condition=1000,
    bdd_val_per_condition=100,
):
    """Create data/ACDC_YOLO (images, labels, ACDC.yaml) from the downloaded data.

    The training pool is the official ACDC train images (1,600), plus, with ``bdd100k_root``, the
    adverse-condition BDD100K images (up to ``bdd_train_per_condition`` per condition drawn from
    BDD100K train and ``bdd_val_per_condition`` from BDD100K val; 0 or None keeps all of them).
    The pool is split into train and val with the ``train_split`` fraction from the config (for
    example 0.8 = 80/20), separately for every weather condition. The test split is always the
    official labeled ACDC validation set (406 images).
    """
    from torch.utils.data import Subset

    output_root = Path(output_root or YOLO_DATASET_PATH).resolve()
    settings = read_preprocessing_settings(config_path)

    for split in ["train", "val", "test"]:
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    ACDC_original_train_dataset = ACDCDetection(root=ACDC_ROOT, image_set="train")    # Load original training images into custom dataset
    ACDC_test_dataset = ACDCDetection(root=ACDC_ROOT, image_set="val")                # Official test set contains no labels. Load val as test images into custom dataset
    print("Skipped crowd/ignore boxes:",
          ACDC_original_train_dataset.skipped_boxes + ACDC_test_dataset.skipped_boxes)
    check_acdc_train_counts(ACDC_original_train_dataset)

    # Everything that may be used for training or validation
    pool = [ACDC_original_train_dataset]
    bdd_info = None
    if bdd100k_root is not None:
        bdd_info = {"root": str(Path(bdd100k_root).resolve())}
        for bdd_split, limit in (("train", bdd_train_per_condition), ("val", bdd_val_per_condition)):
            bdd_dataset = BDD100KDetection(
                bdd100k_root, image_set=bdd_split, max_per_condition=limit or None, seed=settings["seed"]
            )
            per_condition = {c: sum(r["condition"] == c for r in bdd_dataset.records) for c in CONDITIONS}
            print(f"BDD100K {bdd_split}: adding {len(bdd_dataset)} of "
                  f"{sum(bdd_dataset.available_per_condition.values())} adverse-condition images {per_condition}")
            bdd_info[bdd_split] = {
                "per_condition_limit": limit or None,
                "available": bdd_dataset.available_per_condition,
                "added_to_pool": per_condition,
            }
            pool.append(bdd_dataset)

    split_name_subset_dictionary = split_pooled(pool, settings["train_split"], settings["seed"])
    # Use every image in the separate test dataset
    split_name_subset_dictionary["test"] = Subset(ACDC_test_dataset, range(len(ACDC_test_dataset)))

    summary = split_summary(split_name_subset_dictionary)
    print_split_summary(summary)

    validate_existing_yolo_split_files(split_name_subset_dictionary, output_root=output_root)

    create_yolo_dataset(split_name_subset_dictionary, output_root=output_root)

    export_info = {
        "seed": settings["seed"],
        "train_split": settings["train_split"],
        "images": {name: len(subset) for name, subset in split_name_subset_dictionary.items()},
        "per_split_condition_source": summary,
        "bdd100k": bdd_info,
    }
    (output_root / "export_info.json").write_text(json.dumps(export_info, indent=2) + "\n", encoding="utf-8")

    yaml_path = output_root / "ACDC.yaml"
    with open(yaml_path, "w") as yaml_file:
        yaml.safe_dump(build_dataset_yaml(output_root), yaml_file, sort_keys=False)

    # Print the generated dataset YAML
    with open(yaml_path, "r") as yaml_file:
        print(yaml_file.read())


# ---------------------------------------------------------------------------
# RT-DETR (ViT baseline) data loading
# ---------------------------------------------------------------------------


def dataset_root_from_yaml(dataset_yaml, dataset):
    """Resolve the dataset root from the YAML ``path`` field.

    An absolute path is used when it exists, which is the local Windows export.
    A path that does not exist on this machine, including a Windows drive path
    inside an Azure download, falls back to the folder that contains the YAML.
    """
    dataset_yaml = Path(dataset_yaml).resolve()
    candidate = Path(dataset.get("path", "."))
    if candidate.is_absolute():
        return candidate
    joined = dataset_yaml.parent / candidate
    if joined.exists():
        return joined
    return dataset_yaml.parent


def read_rtdetr_dataset_config(dataset_yaml):
    """Resolve the exported train and validation splits and their class order."""
    dataset_yaml = Path(dataset_yaml).resolve()
    dataset = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    dataset_root = dataset_root_from_yaml(dataset_yaml, dataset)
    names = dataset["names"]
    if isinstance(names, dict):
        names = {int(index): name for index, name in names.items()}
        names = [names[index] for index in range(len(names))]
    return dataset_root / dataset["train"], dataset_root / dataset["val"], names


RTDETR_AUGMENTATION_KEYS = frozenset({
    "fliplr",
    "scale",
    "color_jitter",
    "color_jitter_conditions",
    "brightness",
    "contrast",
    "saturation",
    "hue",
})


def read_rtdetr_augmentation_settings(settings):
    """Return the RT-DETR train-time recipe, or ``None`` when augmentation is off."""
    if not settings.get("augmentation"):
        return None
    recipe = dict(settings.get("augmentation_settings") or {})
    unknown = recipe.keys() - RTDETR_AUGMENTATION_KEYS
    if unknown:
        raise ValueError(
            f"Unsupported RT-DETR augmentation options: {', '.join(sorted(unknown))}. "
            f"Allowed: {', '.join(sorted(RTDETR_AUGMENTATION_KEYS))}."
        )
    conditions = recipe.get("color_jitter_conditions", ["night", "rain"])
    if isinstance(conditions, str):
        conditions = [conditions]
    return {
        "fliplr": float(recipe.get("fliplr", 0.0)),
        "scale": float(recipe.get("scale", 0.0)),
        "color_jitter": float(recipe.get("color_jitter", 0.0)),
        "color_jitter_conditions": tuple(str(name) for name in conditions),
        "brightness": float(recipe.get("brightness", 0.2)),
        "contrast": float(recipe.get("contrast", 0.2)),
        "saturation": float(recipe.get("saturation", 0.3)),
        "hue": float(recipe.get("hue", 0.02)),
    }


def weather_condition_from_filename(filename):
    """Return the leading weather token from an exported filename (``fog_...`` → ``fog``)."""
    return Path(filename).name.split("_", 1)[0]


def fog_oversample_weights(image_paths, fog_oversample):
    """Per-image sampler weights: fog images get ``fog_oversample``, others get 1."""
    fog_oversample = float(fog_oversample)
    if fog_oversample < 1:
        raise ValueError("fog_oversample must be >= 1.")
    return [
        fog_oversample if weather_condition_from_filename(path) == "fog" else 1.0
        for path in image_paths
    ]


def split_validation_sources(dataset):
    """Separate exported validation images without changing any training/test split."""
    from copy import copy

    groups = {}
    for source in ("acdc", "bdd"):
        part = copy(dataset)
        part.image_paths = [
            path for path in dataset.image_paths
            if ("_bdd_" in path.stem) == (source == "bdd")
        ]
        part._cached_images = None
        groups[source] = part
    if not groups["acdc"].image_paths:
        raise ValueError("ACDC checkpoint selection requires ACDC validation images.")
    return groups


class RTDetrDataset:
    """Read the same exported PNGs and labels used by the YOLO trainers."""

    def __init__(self, image_directory, processor, image_size, augmentation=None):
        image_directory = Path(image_directory)
        self.image_paths = sorted(
            path for path in image_directory.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if not self.image_paths:
            raise ValueError(f"No exported PNGs or JPEGs found in {image_directory}. Run python -m src.data first.")
        self.label_directory = image_directory.parent.parent / "labels" / image_directory.name
        self.processor = processor
        self.image_size = image_size
        self.augmentation = augmentation
        self._cached_images = None

    def __len__(self):
        return len(self.image_paths)

    def cache_images(self):
        """Keep prepared RGB images in RAM before converting them to tensors.

        Training with augmentation must not use this cache: each sample needs a fresh random draw.
        """
        if self.augmentation:
            raise ValueError("Cannot cache images when RT-DETR augmentation is enabled.")
        if self._cached_images is None:
            self._cached_images = [self._prepare_image(path) for path in self.image_paths]

    def _target_long_side(self):
        """Long side in pixels, optionally jittered by ``scale`` when augmenting."""
        long_side = self.image_size
        scale = 0.0 if self.augmentation is None else self.augmentation.get("scale", 0.0)
        if scale:
            # Same meaning as Ultralytics ``scale``: jitter the resize in [1-scale, 1+scale].
            long_side = max(32, round(self.image_size * random.uniform(1.0 - scale, 1.0 + scale)))
        return long_side

    def _prepare_image(self, image_path, long_side=None):
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        long_side = self.image_size if long_side is None else long_side
        width, height = image.size
        scale = long_side / max(width, height)
        width = max(1, round(width * scale))
        height = max(1, round(height * scale))
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BILINEAR)
        return image, width, height

    @staticmethod
    def pad_bottom_right(image):
        """Pad the bottom and right so both sides are multiples of 32.

        The hybrid encoder upsamples one feature map by 2 and concatenates it with the next.
        Those maps only share a spatial size when the input is a multiple of 32. Padding on the
        bottom and right does not move the image content, so box coordinates stay put.
        """
        width, height = image.size
        padding = (0, 0, -width % 32, -height % 32)
        if padding[2] or padding[3]:
            image = ImageOps.expand(image, border=padding, fill=(114, 114, 114))
        return image

    @staticmethod
    def _flip_left_right(image, annotations, width):
        """Horizontal flip of the image and COCO ``xywh`` boxes."""
        image = ImageOps.mirror(image)
        flipped = []
        for annotation in annotations:
            left, top, box_width, box_height = annotation["bbox"]
            flipped.append({
                **annotation,
                "bbox": [width - left - box_width, top, box_width, box_height],
            })
        return image, flipped

    def _maybe_color_jitter(self, image, image_path):
        """Mild ColorJitter on night/rain (or configured conditions) only."""
        if not self.augmentation or self.augmentation.get("color_jitter", 0.0) <= 0:
            return image
        condition = weather_condition_from_filename(image_path)
        if condition not in self.augmentation.get("color_jitter_conditions", ()):
            return image
        if random.random() >= self.augmentation["color_jitter"]:
            return image
        from torchvision.transforms import ColorJitter

        return ColorJitter(
            brightness=self.augmentation["brightness"],
            contrast=self.augmentation["contrast"],
            saturation=self.augmentation["saturation"],
            hue=self.augmentation["hue"],
        )(image)

    def _load_annotations(self, image_path, width, height):
        annotations = []
        label_path = self.label_directory / f"{image_path.stem}.txt"
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            class_id, center_x, center_y, box_width, box_height = line.split()
            center_x, center_y, box_width, box_height = map(
                float, (center_x, center_y, box_width, box_height)
            )
            # YOLO's normalized centers become COCO pixel corners and sizes.
            annotations.append({
                "category_id": int(class_id),
                "bbox": [
                    (center_x - box_width / 2) * width,
                    (center_y - box_height / 2) * height,
                    box_width * width,
                    box_height * height,
                ],
                "area": box_width * width * box_height * height,
                "iscrowd": 0,
            })
        return annotations

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        if self._cached_images is not None:
            image, width, height = self._cached_images[index]
            annotations = self._load_annotations(image_path, width, height)
        else:
            image, width, height = self._prepare_image(image_path, long_side=self._target_long_side())
            annotations = self._load_annotations(image_path, width, height)
            if self.augmentation and random.random() < self.augmentation.get("fliplr", 0.0):
                image, annotations = self._flip_left_right(image, annotations, width)
            image = self._maybe_color_jitter(image, image_path)

        # Bottom/right padding aligns the feature pyramid without shifting boxes.
        image = self.pad_bottom_right(image)

        encoded = self.processor(
            images=image,
            annotations={"image_id": index, "annotations": annotations},
            do_resize=False,
            do_pad=False,
            return_tensors="pt",
        )
        return {
            "pixel_values": encoded["pixel_values"][0],
            "labels": encoded["labels"][0],
            "fog": weather_condition_from_filename(image_path) == "fog",
        }


def collate_rtdetr(examples):
    """Pad images to a shared HxW (needed when scale jitter varies the long side), then stack.

    Boxes from the processor are normalized ``cxcywh`` in ``[0, 1]`` relative to each image's
    current size. After bottom/right padding they are rescaled to the batch canvas.
    """
    import torch
    import torch.nn.functional as F

    images = [example["pixel_values"] for example in examples]
    max_height = max(image.shape[-2] for image in images)
    max_width = max(image.shape[-1] for image in images)

    batched_images = []
    labels = []
    for example in examples:
        image = example["pixel_values"]
        _, height, width = image.shape
        pad_height = max_height - height
        pad_width = max_width - width
        if pad_height or pad_width:
            # Pad with the same gray used in ``RTDetrDataset`` (114/255).
            image = F.pad(image, (0, pad_width, 0, pad_height), value=114 / 255)
        batched_images.append(image)

        label = {key: value.clone() if torch.is_tensor(value) else value for key, value in example["labels"].items()}
        if pad_height or pad_width:
            boxes = label["boxes"]
            # Normalized cxcywh → new canvas after bottom/right padding only.
            boxes = boxes.clone()
            boxes[:, 0] *= width / max_width
            boxes[:, 1] *= height / max_height
            boxes[:, 2] *= width / max_width
            boxes[:, 3] *= height / max_height
            label["boxes"] = boxes
            if "orig_size" in label:
                label["orig_size"] = torch.tensor([max_height, max_width], dtype=label["orig_size"].dtype)
            if "size" in label:
                label["size"] = torch.tensor([max_height, max_width], dtype=label["size"].dtype)
        labels.append(label)

    batch = {"pixel_values": torch.stack(batched_images), "labels": labels}
    if examples and all("fog" in example for example in examples):
        batch["fog"] = torch.tensor([bool(example["fog"]) for example in examples])
    return batch


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export the ACDC YOLO-format dataset.")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH,
        help="Config providing the shared seed and train_split (default: configs/primary.yaml).",
    )
    parser.add_argument(
        "--bdd100k", nargs="?", type=Path, const=BDD100K_ROOT, default=None, metavar="DIR",
        help="Also add adverse-condition BDD100K images from DIR (default: data/BDD100K) "
             "to the pool that is split into train and val (train_split in the config).",
    )
    parser.add_argument(
        "--bdd-train-per-condition", type=int, default=1000,
        help="Max BDD100K train images added to the pool per condition (fog/night/rain/snow); 0 = no limit (default: 1000).",
    )
    parser.add_argument(
        "--bdd-val-per-condition", type=int, default=100,
        help="Max BDD100K val images added to the pool per condition; 0 = no limit (default: 100).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Export folder (default: data/ACDC_YOLO). Use a new folder when changing the data mix.",
    )
    args = parser.parse_args(argv)
    for option in ("bdd_train_per_condition", "bdd_val_per_condition"):
        if getattr(args, option) < 0:
            parser.error(f"--{option.replace('_', '-')} cannot be negative.")
    prepare_dataset(
        args.config,
        output_root=args.output_dir,
        bdd100k_root=args.bdd100k,
        bdd_train_per_condition=args.bdd_train_per_condition,
        bdd_val_per_condition=args.bdd_val_per_condition,
    )


if __name__ == "__main__":
    main()
