from pathlib import Path
import sys

# Allow both direct script execution and python -m scripts.<command>.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.terminal_log import terminal_log

import argparse
import json
import yaml
from src import constants
import shutil
from torch.utils.data import Subset
from src.datasets.acdc_dataset import ACDCDetection
from src.datasets.BDD100k_dataset import BDD100kDetection

# Choose the smallest recording of each weather condition for validation. The rest of the images are used for training
VALIDATION_RECORDINGS = {
    "fog": "0476",
    "night": "0351",
    "rain": "0402",
    "snow": "0122",
}


def get_training_validation_indexes(dataset):
    """Hold out every chapter of one recording per weather."""
    train_indexes = []
    val_indexes = []
    for index, record in enumerate(dataset.records):
        # The final four digits identify the recording across GoPro chapters
        recording = Path(record["image_path"]).parent.name[-4:]
        if recording == VALIDATION_RECORDINGS[record["condition"]]:
            val_indexes.append(index)
        else:
            train_indexes.append(index)
    return train_indexes, val_indexes


def get_export_filename(record):
    """Preserve BDD100K fog tags for preview selection."""
    filename = record["filename"]
    if record.get("weather") == "foggy":
        return f"fog_{filename}"
    return filename


def validate_existing_yolo_split_files(split_name_subset_dictionary, dataset_output_dir):
    """Check current exported files against the expected split contents before copying"""
    # Check every split before copying anything. Old exports must match this split
    for split_name, subset in split_name_subset_dictionary.items():
        expected_image_names = {
            get_export_filename(subset.dataset.records[i]) for i in subset.indices
        }
        expected_label_names = {
            f"{Path(name).stem}.txt" for name in expected_image_names
        }

        for folder_name, expected_names in (
            ("images", expected_image_names),
            ("labels", expected_label_names),
        ):
            output_dir = dataset_output_dir / folder_name / split_name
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
                    "Choose a new output folder for this dataset in constants.py, "
                    "then rerun preprocess.py."
                )


def acdc_box_to_yolo(box, image_width, image_height):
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
        class_id = constants.CLASS_NAME_TO_ID[class_name]
        x_center, y_center, box_width, box_height = acdc_box_to_yolo(
            obj["bbox"],
            image_width,
            image_height,
        )
        yolo_labels.append(f"{class_id} {x_center:.10f} {y_center:.10f} {box_width:.10f} {box_height:.10f}")

    return sorted(yolo_labels)

def create_yolo_dataset(split_name_subset_dictionary, dataset_output_dir):
    for split_name, subset in split_name_subset_dictionary.items():
        image_output_dir = dataset_output_dir / "images" / split_name
        label_output_dir = dataset_output_dir / "labels" / split_name
        image_output_dir.mkdir(parents=True, exist_ok=True)
        label_output_dir.mkdir(parents=True, exist_ok=True)

        for image, target in subset:
            # Get image and save it to the appropriate directory
            image_filename = get_export_filename(target)
            shutil.copy2(target["image_path"], image_output_dir / image_filename)

            # Get YOLO labels, write them to a text file, save it to the appropriate directory
            yolo_labels = get_YOLO_labels(image, target["objects"])
            label_path = label_output_dir / f"{Path(image_filename).stem}.txt"
            label_text = "\n".join(yolo_labels) + ("\n" if yolo_labels else "")
            label_path.write_text(label_text, encoding="utf-8")


def export_acdc_crowd_annotations(test_dataset, output_dir):
    """Save test crowd boxes in pixel xyxy coordinates, keyed by exported filename."""
    annotations = {}
    for index in test_dataset.indices:
        record = test_dataset.dataset.records[index]
        if not record["crowd_objects"]:
            continue
        boxes = []
        for obj in record["crowd_objects"]:
            left, top, width, height = obj["bbox"]
            boxes.append({
                "class_id": constants.CLASS_NAME_TO_ID[obj["name"]],
                "bbox": [left, top, left + width, top + height],
            })
        annotations[get_export_filename(record)] = boxes
    path = output_dir / constants.ACDC_CROWD_ANNOTATIONS_FILENAME
    path.write_text(json.dumps(annotations, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prepare_ACDC_dataset():
    output_dir = constants.YOLO_DATASET_PATH_ACDC

    ACDC_original_train_dataset = ACDCDetection(root=constants.ACDC_ROOT, image_set="train")    # Load original training images into custom dataset
    ACDC_test_dataset = ACDCDetection(root=constants.ACDC_ROOT, image_set="val")                # Official test set contains no labels. Load val as test images into cusotm dataset
    print("Excluded crowd/ignore boxes from YOLO labels:",
          ACDC_original_train_dataset.skipped_boxes + ACDC_test_dataset.skipped_boxes)

    train_indexes, val_indexes = get_training_validation_indexes(ACDC_original_train_dataset)

    # Create datasets that select the chosen images
    train_dataset = Subset(ACDC_original_train_dataset, train_indexes)
    val_dataset = Subset(ACDC_original_train_dataset, val_indexes)


    # Use every image in the separate test dataset
    test_dataset = Subset(ACDC_test_dataset, range(len(ACDC_test_dataset)))

    # Collect the datasets and print their sizes.
    split_name_subset_dictionary = {
        "train": train_dataset,
        "val": val_dataset,
        "test": test_dataset,
    }
    for split_name, subset in split_name_subset_dictionary.items():
        print(f"{split_name}: {len(subset)} images")

    create_yolo_dataset(split_name_subset_dictionary, output_dir)
    export_acdc_crowd_annotations(test_dataset, output_dir)

    yaml_path = output_dir / "ACDC.yaml"
    with yaml_path.open("w", encoding="utf-8") as yaml_file:
        yaml.safe_dump(constants.ACDC_YAML, yaml_file, sort_keys=False)

    print(yaml_path.read_text(encoding="utf-8"))


def prepare_BDD100K_dataset():
    output_dir = constants.YOLO_DATASET_PATH_BDD100K

    BDD100K_train_dataset = BDD100kDetection(root=constants.BDD100K_ROOT, image_set="train")  # Load original training images into custom dataset
    BDD100K_val_dataset = BDD100kDetection(root=constants.BDD100K_ROOT, image_set="val")      # Load original validation images into custom dataset
    print("Skipped boxes outside the shared ACDC classes:",
          BDD100K_train_dataset.skipped_boxes + BDD100K_val_dataset.skipped_boxes)

    # Collect the datasets and print their sizes.
    split_name_subset_dictionary = {
        "train": Subset(BDD100K_train_dataset, range(len(BDD100K_train_dataset))),
        "val": Subset(BDD100K_val_dataset, range(len(BDD100K_val_dataset))),
    }
    for split_name, subset in split_name_subset_dictionary.items():
        print(f"{split_name}: {len(subset)} images")

    validate_existing_yolo_split_files(split_name_subset_dictionary, output_dir)

    create_yolo_dataset(split_name_subset_dictionary, output_dir)

    yaml_path = output_dir / "BDD100K.yaml"
    with yaml_path.open("w", encoding="utf-8") as yaml_file:
        yaml.safe_dump(constants.BDD100K_YAML, yaml_file, sort_keys=False)

    print(yaml_path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Create YOLO datasets.")
    parser.add_argument(
        "--dataset",
        choices=("acdc", "bdd100k"),
        help="Create only the selected dataset. By default, create both.",
    )
    args = parser.parse_args()

    if args.dataset in (None, "bdd100k"):
        with terminal_log(constants.YOLO_DATASET_PATH_BDD100K / "preprocess.txt"):
            prepare_BDD100K_dataset()
    if args.dataset in (None, "acdc"):
        with terminal_log(constants.YOLO_DATASET_PATH_ACDC / "preprocess.txt"):
            prepare_ACDC_dataset()


if __name__ == "__main__":
    main()
