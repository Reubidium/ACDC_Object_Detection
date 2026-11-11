"""Evaluate the best checkpoint from one ACDC run on the held-out test split."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import torch
import yaml
from torchmetrics.detection import MeanAveragePrecision

from constants import ACDC_WEATHERS


PROJECT_ROOT = Path(__file__).resolve().parent
IOU_THRESHOLDS = [threshold / 100 for threshold in range(50, 91, 5)]
SCORE_THRESHOLD = 0.001


def load_run_configuration(run_directory):
    """Read the dataset and checkpoint paths recorded by run.py."""
    configuration_path = run_directory / "configuration.json"
    configuration = json.loads(configuration_path.read_text(encoding="utf-8"))

    checkpoint_path = configuration.get("best_checkpoint")
    if not checkpoint_path:
        raise ValueError(f"No best checkpoint recorded in {configuration_path}. Finish training first.")
    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Best checkpoint not found at {checkpoint}")

    dataset_yaml = Path(configuration["dataset_yaml"])
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found at {dataset_yaml}. Run preprocess.py first.")

    return configuration, checkpoint, dataset_yaml


def load_test_data(dataset_yaml):
    """Load the test images and convert exported YOLO labels to pixel corners."""
    dataset = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    dataset_root = dataset_yaml.parent / dataset.get("path", ".")
    image_directory = dataset_root / dataset["test"]
    label_directory = image_directory.parent.parent / "labels" / image_directory.name
    class_names = dataset["names"]
    if isinstance(class_names, dict):
        class_names = [name for _, name in sorted(class_names.items(), key=lambda entry: int(entry[0]))]

    image_paths = sorted(image_directory.glob("*.png"))
    if not image_paths:
        raise ValueError(f"No test PNGs found in {image_directory}. Run preprocess.py first.")

    targets = {}
    weather_groups = {weather: [] for weather in ACDC_WEATHERS}
    for image_path in image_paths:
        weather = image_path.name.split("_", 1)[0]
        if weather not in weather_groups:
            raise ValueError(f"Cannot identify the weather for {image_path.name}")
        weather_groups[weather].append(image_path.name)

        with Image.open(image_path) as image:
            width, height = image.size

        label_path = label_directory / f"{image_path.stem}.txt"
        boxes = []
        labels = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            class_id, center_x, center_y, box_width, box_height = line.split()
            center_x, center_y, box_width, box_height = map(
                float, (center_x, center_y, box_width, box_height)
            )
            labels.append(int(class_id))
            boxes.append([
                (center_x - box_width / 2) * width,
                (center_y - box_height / 2) * height,
                (center_x + box_width / 2) * width,
                (center_y + box_height / 2) * height,
            ])

        targets[image_path.name] = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }

    return image_paths, targets, weather_groups, class_names


def predict_yolo(checkpoint, dataset_yaml, settings, device, class_names):
    """Collect predictions from a standard YOLO or IA-YOLO test pass."""
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator

    from IA_YOLO import IAValidator

    predictions = {}
    base_validator = IAValidator if settings["model"] == "ia_yolo" else DetectionValidator

    class TestValidator(base_validator):
        """Reuse test preprocessing and collect detections for the shared AP calculation."""

        def get_desc(self):
            return "Collecting test predictions"

        def update_metrics(self, batch_predictions, batch):
            for index, prediction in enumerate(batch_predictions):
                sample = self._prepare_batch(index, batch)
                scaled = self.scale_preds(prediction, sample)
                predictions[Path(sample["im_file"]).name] = {
                    "boxes": scaled["bboxes"].float().cpu(),
                    "labels": scaled["cls"].long().cpu(),
                    "scores": scaled["conf"].float().cpu(),
                }

        def get_stats(self):
            return {}

        def print_results(self):
            pass

    model = YOLO(str(checkpoint), task="detect")
    if model.names != dict(enumerate(class_names)):
        raise ValueError("The saved YOLO class order does not match the dataset YAML.")

    with TemporaryDirectory() as output_directory:
        model.val(
            validator=TestValidator,
            data=str(dataset_yaml),
            split="test",
            imgsz=settings["image_size"],
            batch=settings["batch_size"],
            device=device,
            workers=0,
            cache=False,
            rect=True,
            augment=False,
            conf=SCORE_THRESHOLD,
            max_det=300,
            plots=False,
            save_json=False,
            save_txt=False,
            project=output_directory,
            name="test",
        )

    return predictions


def predict_rtdetr(checkpoint, image_paths, image_size, device, class_names):
    """Predict on the held-out images and return boxes in original image pixels."""
    from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

    from train_ViT import RTDetrDataset

    processor = RTDetrImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = RTDetrV2ForObjectDetection.from_pretrained(checkpoint, local_files_only=True)
    model_class_names = {int(index): name for index, name in model.config.id2label.items()}
    if model_class_names != dict(enumerate(class_names)):
        raise ValueError("The saved RT-DETR class order does not match the dataset YAML.")
    model = model.to(device).eval()
    dataset = RTDetrDataset(image_paths[0].parent, processor, image_size)

    predictions = {}
    for image_path in image_paths:
        with Image.open(image_path) as original:
            original_width, original_height = original.size
        image, resized_width, resized_height = dataset._prepare_image(image_path)

        # RT-DETR predicts against the padded canvas used during training.
        inputs = processor(images=image, do_resize=False, do_pad=False, return_tensors="pt")
        target_sizes = torch.tensor([[image.height, image.width]], device=device)
        with torch.inference_mode():
            outputs = model(pixel_values=inputs["pixel_values"].to(device))
            detections = processor.post_process_object_detection(
                outputs, threshold=SCORE_THRESHOLD, target_sizes=target_sizes
            )[0]

        # Clip away the padding, then undo the resize on each axis.
        boxes = detections["boxes"].detach().to(device="cpu", dtype=torch.float32).clone()
        boxes[:, 0::2].clamp_(0, resized_width).mul_(original_width / resized_width)
        boxes[:, 1::2].clamp_(0, resized_height).mul_(original_height / resized_height)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        predictions[image_path.name] = {
            "boxes": boxes[valid],
            "labels": detections["labels"].to(device="cpu", dtype=torch.int64)[valid],
            "scores": detections["scores"].to(device="cpu", dtype=torch.float32)[valid],
        }

    return predictions


def compute_average_precision(predictions, targets, weather_groups, class_names):
    """Compute per-class AP and mean AP for each weather subset."""

    def compute_map(image_names, class_metrics=False):
        metric = MeanAveragePrecision(
            box_format="xyxy", iou_thresholds=IOU_THRESHOLDS, class_metrics=class_metrics
        )
        metric.update(
            [predictions[name] for name in image_names],
            [targets[name] for name in image_names],
        )
        return metric.compute()

    scores = compute_map(list(targets), class_metrics=True)
    class_ap = dict(zip(
        scores["classes"].reshape(-1).tolist(),
        scores["map_per_class"].reshape(-1).tolist(),
        strict=True,
    ))

    rows = []
    for class_id, class_name in enumerate(class_names):
        ap = class_ap.get(class_id, -1.0)
        image_count = sum(bool((target["labels"] == class_id).any()) for target in targets.values())
        rows.append(("class", class_name, image_count, ap))

    for weather, image_names in weather_groups.items():
        ap = compute_map(image_names)["map"].item() if image_names else -1.0
        rows.append(("weather", weather, len(image_names), ap))

    return rows


def save_average_precision(rows, output_directory):
    """Write AP as a fraction, with a blank entry when it is undefined."""
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / "average_precision.csv"
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["group", "name", "images", "ap50_90"])
        for group, name, image_count, ap in rows:
            writer.writerow([group, name, image_count, f"{ap:.6f}" if ap >= 0 else ""])
    return output_path


def evaluate_run(run_directory, requested_device):
    """Evaluate one run and save its test scores alongside the checkpoint."""
    configuration, checkpoint, dataset_yaml = load_run_configuration(run_directory)
    settings = configuration["settings"]
    model_type = settings["model"]
    device = requested_device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif model_type != "rtdetr" and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    image_paths, targets, weather_groups, class_names = load_test_data(dataset_yaml)
    print(
        "\n========== Test Evaluation ==========\n"
        f"  Experiment:       {configuration['experiment']}\n"
        f"  Best checkpoint:  {checkpoint}\n"
        f"  Test images:      {len(image_paths):,}\n"
        f"  Image size:       {settings['image_size']} (long side)\n"
        f"  Device:           {device}\n"
        "  IoU thresholds:   0.50 to 0.90 in steps of 0.05\n"
        "====================================="
    )

    if model_type in {"yolo", "ia_yolo"}:
        predictions = predict_yolo(checkpoint, dataset_yaml, settings, device, class_names)
    elif model_type == "rtdetr":
        predictions = predict_rtdetr(checkpoint, image_paths, settings["image_size"], device, class_names)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    if predictions.keys() != targets.keys():
        raise ValueError("The checkpoint must be evaluated on every image in the exported test split.")

    rows = compute_average_precision(predictions, targets, weather_groups, class_names)
    output_path = save_average_precision(rows, run_directory / "evaluation")
    print(f"Test AP saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, help="Directory containing configuration.json.")
    parser.add_argument("--device", default="auto", help="Inference device (default: auto).")
    arguments = parser.parse_args()

    run_directory = (PROJECT_ROOT / arguments.run_directory).resolve()
    evaluate_run(run_directory, arguments.device)


if __name__ == "__main__":
    main()
