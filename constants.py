from pathlib import Path
from acdc_dataset import ACDCDetection, CLASSES as ACDC_CLASSES, CONDITIONS as ACDC_WEATHERS

ACDC_ROOT = Path("./data/ACDC")
YOLO_DATASET_PATH = Path("./data/ACDC_YOLO")
CLASS_NAME_TO_ID = {
    class_name: class_id
    for class_id, class_name in enumerate(ACDC_CLASSES)
    }
ACDC_YAML = {
    "path": str(YOLO_DATASET_PATH.resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": len(ACDC_CLASSES),
    "names": ACDC_CLASSES,
}

NUM_IMAGES_PER_WEATHER = 400