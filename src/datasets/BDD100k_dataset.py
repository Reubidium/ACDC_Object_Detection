"""
Builds a custom dataset class for BDD100K images and their object annotations.
Validates image paths, classes, and bounding boxes. Loads each RGB image and
its annotations. Maps the BDD100K class names to the ACDC class names, skipping unknown classes (i.e., traffic light and traffic sign).
"""

import json
import math
from pathlib import Path
from PIL import Image
from src.datasets.acdc_dataset import CLASSES

IMAGE_SIZE = (1280, 720)
CLASS_NAMES = {"bike": "bicycle", "motor": "motorcycle"}

class BDD100kDetection:
    """Read the official train or validation split using the 2018 JSON labels."""

    def __init__(self, root, image_set):
        root = Path(root).expanduser().resolve()
        annotation_path = root / "labels" / f"bdd100k_labels_images_{image_set}.json"
        image_directory = root / "images" / image_set
        image_index = {}
        for path in image_directory.rglob("*.jpg"):
            if path.name in image_index:
                raise ValueError(f"Duplicate JPEG filename in {image_directory}: {path.name}")
            image_index[path.name] = path

        self.records = []
        self.skipped_boxes = 0
        seen_names = set()
        width, height = IMAGE_SIZE

        with annotation_path.open(encoding="utf-8-sig") as annotation_file:
            annotations = json.load(annotation_file)

        # Only images with a matching annotation record are added to the dataset
        for annotation in annotations:
            filename = annotation["name"]
            if filename in seen_names:
                raise ValueError(f"Duplicate image annotation in {annotation_path}: {filename}")
            if filename not in image_index:
                raise FileNotFoundError(f"No JPEG named {filename} in {image_directory}.")
            seen_names.add(filename)

            attributes = annotation["attributes"]
            self.records.append({
                "image_path": str(image_index[filename]),
                "filename": filename,
                "image_id": Path(filename).stem,
                "source_split": image_set,
                "width": width,
                "height": height,
                "weather": attributes["weather"],
                "timeofday": attributes["timeofday"],
                "objects": self._read_objects(annotation, width, height),
            })

        if not self.records:
            raise ValueError(f"No image annotations found in {annotation_path}.")

    def _read_objects(self, annotation, width, height):
        """Read detection boxes in the format expected by the YOLO exporter."""
        objects = []
        for label in annotation["labels"]:
            box = label.get("box2d")
            if box is None:
                continue  # Lane and drivable-area polygons are separate annotations.

            category = label["category"]
            class_name = CLASS_NAMES.get(category, category)
            if class_name not in CLASSES:
                self.skipped_boxes += 1
                continue

            x1, y1, x2, y2 = (box[key] for key in ("x1", "y1", "x2", "y2"))
            if not all(type(value) in (int, float) and math.isfinite(value)
                       for value in (x1, y1, x2, y2)):
                raise ValueError(f"Invalid box in {annotation['name']}: {box}")
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Box falls outside {annotation['name']} or has no area: {box}")

            objects.append({"name": class_name, "bbox": [x1, y1, x2 - x1, y2 - y1]})
        return objects

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        """Return one RGB image and its target dictionary."""
        target = self.records[index]
        with Image.open(target["image_path"]) as opened:
            if opened.size != (target["width"], target["height"]):
                raise ValueError(f"Unexpected BDD100K image dimensions: {target['image_path']}")
            image = opened.convert("RGB")
        return image, target
