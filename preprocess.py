import constants
import random
import shutil
from torch.utils.data import Subset
from acdc_dataset import ACDCDetection, CLASSES as ACDC_CLASSES, CONDITIONS as ACDC_WEATHERS
from utils import load_config
from pathlib import Path

def get_image_path_and_id(dataset, image_index):
    record = dataset.records[image_index]
    return record["image_path"], record["image_id"]

def get_training_validation_indexes(original_train_dataset, train_split, seed):
    train_indexes = []
    val_indexes = []
    random_generator = random.Random(seed)

    for current_weather in ACDC_WEATHERS:
        # Find the indices of all images with this weather condition
        weather_indices = []
        for image_index, record in enumerate(original_train_dataset.records):
            if record["condition"] == current_weather:
                weather_indices.append(image_index)

        # Check that we found the expected number of images
        if len(weather_indices) != constants.NUM_IMAGES_PER_WEATHER:
            raise ValueError(
                f"Expected {constants.NUM_IMAGES_PER_WEATHER} official training images for {current_weather}."
            )

        # Sort index values for reproducible shuffle behavior
        weather_indices.sort(
            key=lambda i: get_image_path_and_id(original_train_dataset, i)
        )

        # Reuse the seeded generator for a reproducible shuffle of each weather group.
        random_generator.shuffle(weather_indices)

        # Split indexes between training and validation
        training_count = int(train_split * len(weather_indices))
        training_for_weather = weather_indices[:training_count]
        validation_for_weather = weather_indices[training_count:]

        # Extend adds individual indices rather than a nested list
        train_indexes.extend(training_for_weather)
        val_indexes.extend(validation_for_weather)


def read_setting(config, name, default):
    """Read a configuration value and print whether it came from JSON or a default."""
    value = config.get(name, default)
    source = "JSON file" if name in config else "default; no JSON value loaded"
    print(f"Using {name} = {value} ({source})")
    return value


def read_preprocessing_settings():
    """Read preparation settings and print the values used for this dataset."""
    config = load_config(Path("configs/experiment.json"))
    settings = {
        "batch_size": read_setting(config, "batch_size", default=64),
        "image_size": read_setting(config, "image_size", default=32),
        "seed": read_setting(config, "seed", default=8),
        "preprocessing_file": read_setting(
            config, "preprocessing_file", "cifar100_preprocessing.pkl"
        ),
        "train_split": read_setting(config, "train_split", default=0.9),
    }
    settings["val_split"] = 1.0 - settings["train_split"]
    print(f"Using val_split = {settings['val_split']:.2f} (derived from train_split)")
    return settings


def validate_existing_yolo_split_files(split_name_subset_dictionary):
    """Check current exported files against the expected split contents before copying"""
    # Check every split before copying anything. Old exports must match this split
    for split_name, subset in split_name_subset_dictionary.items():
        expected_image_names = {
            subset.dataset.records[i]["filename"] for i in subset.indices
        }
        expected_label_names = {
            f"{Path(name).stem}.txt" for name in expected_image_names
        }

        for folder_name, expected_names in (
            ("images", expected_image_names),
            ("labels", expected_label_names),
        ):
            output_dir = constants.YOLO_DATASET_PATH / folder_name / split_name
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
                    "In the setup cell, change YOLO_DATASET_PATH to a new folder, "
                    'for example Path("./data/ACDC_YOLO_run2"), then rerun the notebook '
                    "from the top. The notebook will create the new folders automatically."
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

def create_yolo_dataset(split_name_subset_dictionary):
    for split_name, subset in split_name_subset_dictionary.items():
        image_output_dir = constants.YOLO_DATASET_PATH / "images" / split_name
        label_output_dir = constants.YOLO_DATASET_PATH / "labels" / split_name
        image_output_dir.mkdir(parents=True, exist_ok=True)
        label_output_dir.mkdir(parents=True, exist_ok=True)

        for image, target in subset:
            # Get image and save it to the appropriate directory
            image_filename = target["filename"]
            shutil.copy2(target["image_path"], image_output_dir / image_filename)

            # Get YOLO labels, write them to a text file, save it to the appropriate directory
            yolo_labels = get_YOLO_labels(image, target["objects"])
            label_path = label_output_dir / f"{Path(image_filename).stem}.txt"
            label_text = "\n".join(yolo_labels) + ("\n" if yolo_labels else "")
            label_path.write_text(label_text, encoding="utf-8")


def prepare_dataset():
    settings = read_preprocessing_settings()
    
    for split in ["train", "val", "test"]:
        (constants.YOLO_DATASET_PATH / "images" / split).mkdir(parents=True, exist_ok=True)
        (constants.YOLO_DATASET_PATH / "labels" / split).mkdir(parents=True, exist_ok=True)

    ACDC_original_train_dataset = ACDCDetection(root=constants.ACDC_ROOT, image_set="train")    # Load original training images into custom dataset
    ACDC_test_dataset = ACDCDetection(root=constants.ACDC_ROOT, image_set="val")                # Official test set contains no labels. Load val as test images into cusotm dataset
    print("Skipped crowd/ignore boxes:",
          ACDC_original_train_dataset.skipped_boxes + ACDC_test_dataset.skipped_boxes)

    train_indexes, val_indexes = get_training_validation_indexes(ACDC_original_train_dataset, settings["train_split"], settings["seed"])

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

    validate_existing_yolo_split_files(split_name_subset_dictionary)

    create_yolo_dataset(split_name_subset_dictionary)

if __name__ == "__main__":
    prepare_dataset()