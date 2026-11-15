from pathlib import Path
from acdc_dataset import ACDCDetection, CLASSES as ACDC_CLASSES, CONDITIONS as ACDC_WEATHERS

ACDC_ROOT = Path("./data/ACDC")
YOLO_DATASET_PATH_ACDC = Path("./data/ACDC_YOLO")
ACDC_CROWD_ANNOTATIONS_FILENAME = "crowd_annotations.json"
CLASS_NAME_TO_ID = {
    class_name: class_id
    for class_id, class_name in enumerate(ACDC_CLASSES)
    }
ACDC_YAML = {
    "path": str(YOLO_DATASET_PATH_ACDC.resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": len(ACDC_CLASSES),
    "names": ACDC_CLASSES,
}

BDD100K_ROOT = Path("./data/BDD100k")
YOLO_DATASET_PATH_BDD100K = Path("./data/BDD100K_YOLO")
BDD100K_YAML = {
    "path": str(YOLO_DATASET_PATH_BDD100K.resolve()),
    "train": "images/train",
    "val": "images/val",
    "nc": len(ACDC_CLASSES),
    "names": ACDC_CLASSES,
}
