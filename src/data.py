"""
Builds a custom dataset class for ACDC images and their object annotations.
Validates image paths, classes, and bounding boxes. Loads each RGB image and
its annotations, including crowd boxes with their iscrowd flag.
"""

from collections import defaultdict
import json
import math
from pathlib import Path
from PIL import Image


CLASSES = ["person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
CONDITIONS = ("fog", "night", "rain", "snow")


class ACDCDetection:
    """Read an official train, val, or unlabeled test split.

    Targets contain ``has_annotations``: True for labeled train/val images
    (even with no objects), False for test images. Object metadata preserves
    original COCO IDs and area; category IDs are not contiguous model labels.
    """

    def __init__(self, root, image_set="train", image_root=None):
        # Check for valid image set argument
        if image_set not in ("train", "val", "test"):
            raise ValueError("Use image_set='train', 'val', or 'test'.")
        self.has_annotations = image_set != "test"

        # Check for the expected JSON file in the root directory or its subfolders.
        root = Path(root).expanduser().resolve()
        suffix = "gt_detection" if self.has_annotations else "image_info"
        filename = f"instancesonly_{image_set}_{suffix}.json"
        matches = [p for p in root.rglob(filename)
                   if not any(part.endswith("_ref") for part in p.parts)]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one {filename} under {root}; found {len(matches)}. "
                "Extract gt_detection_trainval.zip here. JSONs containing "
                "'_gt_ref_detection' label different, normal reference images; do not rename them."
            )

        # Validate the complete official split, including unlabeled test images.
        with matches[0].open() as annotation_file:
            data = json.load(annotation_file)
        self.annotation_path = matches[0]
        self.categories = data["categories"]
        expected_count = {"train": 1600, "val": 406, "test": 2000}[image_set]
        if len(data["images"]) != expected_count:
            raise ValueError(f"Official {image_set} needs {expected_count} images.")

        # Check that the eight ACDC classes are present and unique
        categories = {category["id"]: category["name"] for category in data["categories"]}
        if (len(categories) != len(data["categories"]) or len(categories) != len(CLASSES) or set(categories.values()) != set(CLASSES)):
            raise ValueError(f"Expected the eight ACDC classes: {CLASSES}")

        # Build temporary lookup of image filenames to their full paths and weather conditions
        # so that the program does not need to keep recursively searching the disk for each image
        image_index = defaultdict(list)

        image_folder = Path(image_root).expanduser().resolve() if image_root else root / "rgb_anon"
        image_paths = sorted(image_folder.rglob("*_rgb_anon.png"))

        for path in image_paths:
            path_parts = path.relative_to(image_folder).parts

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
                has_annotations=self.has_annotations,
            )
            self.records.append(target)
            records_by_id[image_id] = target

        # Attach annotations to their images, validating boxes and retaining crowds
        annotations = data["annotations"] if self.has_annotations else []
        for annotation in annotations:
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
            
            # Explicitly ignored annotations remain excluded; crowd status alone is not a reason to skip.
            if annotation.get("ignore", 0):
                self.skipped_boxes += 1
                continue
            
            # Store valid, non-ignored boxes as named objects on their image.
            target["objects"].append(dict(
                name=categories[category_id], bbox=list(box),
                id=annotation["id"], category_id=category_id,
                area=annotation["area"],
                iscrowd=int(bool(annotation.get("iscrowd", 0))),
            ))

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
