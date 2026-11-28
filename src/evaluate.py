"""Evaluate the best checkpoint from one ACDC run on the held-out test split.

Usage:
    python -m src.evaluate runs/<experiment>/<timestamp> [--device auto]
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import torch
import yaml

from .data import ACDC_WEATHERS, dataset_root_from_yaml
from .metrics import SCORE_THRESHOLD, compute_average_precision, format_average_precision, save_average_precision
from .report import save_report
from .utils import PROJECT_ROOT, select_device


def load_run_configuration(run_directory):
    """Read the dataset and checkpoint paths recorded by src.train."""
    configuration_path = run_directory / "configuration.json"
    configuration = json.loads(configuration_path.read_text(encoding="utf-8"))

    checkpoint_path = configuration.get("best_checkpoint")
    if not checkpoint_path:
        # Interrupted/in-progress RT-DETR runs save best_model each epoch, before
        # the top-level configuration is finalized at the end of training.
        saved_best = run_directory / "best_model"
        if (configuration["settings"]["model"] == "rtdetr"
                and (saved_best / "config.json").is_file()
                and (saved_best / "model.safetensors").is_file()):
            checkpoint_path = str(saved_best.resolve())
            configuration["best_checkpoint"] = checkpoint_path
        else:
            raise ValueError(f"No best checkpoint recorded or saved in {configuration_path}.")
    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Best checkpoint not found at {checkpoint}")

    dataset_yaml = Path(configuration["dataset_yaml"])
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found at {dataset_yaml}. Run python -m src.data first.")

    return configuration, checkpoint, dataset_yaml


def load_test_data(dataset_yaml):
    """Load the test images and convert exported YOLO labels to pixel corners."""
    dataset = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    dataset_root = dataset_root_from_yaml(dataset_yaml, dataset)
    image_directory = dataset_root / dataset["test"]
    label_directory = image_directory.parent.parent / "labels" / image_directory.name
    class_names = dataset["names"]
    if isinstance(class_names, dict):
        class_names = [name for _, name in sorted(class_names.items(), key=lambda entry: int(entry[0]))]

    image_paths = sorted(image_directory.glob("*.png"))
    if not image_paths:
        raise ValueError(f"No test PNGs found in {image_directory}. Run python -m src.data first.")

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

    from .models.ia_yolo import IAValidator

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
    from transformers import RTDetrImageProcessor

    from .data import RTDetrDataset
    from .models.rtdetr import FRONTEND_WEIGHTS, prepare_rtdetr

    processor = RTDetrImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    image_adaptive = (Path(checkpoint) / FRONTEND_WEIGHTS).is_file()
    model = prepare_rtdetr(checkpoint, class_names, image_adaptive=image_adaptive)
    detector = model.detector if image_adaptive else model
    model_class_names = {int(index): name for index, name in detector.config.id2label.items()}
    if model_class_names != dict(enumerate(class_names)):
        raise ValueError("The saved RT-DETR class order does not match the dataset YAML.")
    model = model.to(device).eval()
    dataset = RTDetrDataset(image_paths[0].parent, processor, image_size)

    predictions = {}
    for image_index, image_path in enumerate(image_paths, 1):
        with Image.open(image_path) as original:
            original_width, original_height = original.size
        image, resized_width, resized_height = dataset._prepare_image(image_path)
        # Same bottom/right multiple-of-32 canvas as training. Without it, FPN levels
        # differ by one pixel and the encoder cannot concatenate them.
        image = dataset.pad_bottom_right(image)

        # RT-DETR predicts against the padded canvas used during training.
        inputs = processor(images=image, do_resize=False, do_pad=False, return_tensors="pt")
        target_sizes = torch.tensor([[image.height, image.width]], device=device)
        with torch.inference_mode():
            arguments = {"pixel_values": inputs["pixel_values"].to(device)}
            if image_adaptive:
                arguments["fog_mask"] = torch.tensor(
                    [image_path.name.startswith("fog_")], device=device
                )
            outputs = model(**arguments)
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
        if image_index == 1 or image_index % 50 == 0 or image_index == len(image_paths):
            print(f"  Evaluated {image_index:,}/{len(image_paths):,} images", flush=True)

    return predictions


def evaluate_run(run_directory, requested_device):
    """Evaluate one run and save its test scores alongside the checkpoint."""
    configuration, checkpoint, dataset_yaml = load_run_configuration(run_directory)
    settings = configuration["settings"]
    model_type = settings["model"]
    device = select_device(requested_device, allow_mps=model_type != "rtdetr")

    image_paths, targets, weather_groups, class_names = load_test_data(dataset_yaml)
    print(
        "\n========== Test Evaluation ==========\n"
        f"  Experiment:       {configuration['experiment']}\n"
        f"  Best checkpoint:  {checkpoint}\n"
        f"  Test images:      {len(image_paths):,}\n"
        f"  Image size:       {settings['image_size']} (long side)\n"
        f"  Device:           {device}\n"
        "  IoU thresholds:   0.50 to 0.95 in steps of 0.05 (COCO)\n"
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
    print("\n" + format_average_precision(rows))
    print(f"\nTest scores saved to {output_path}")
    print(f"Report and figures saved to {save_report(run_directory, configuration, rows)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_directory", type=Path, help="Directory containing configuration.json.")
    parser.add_argument("--device", default="auto", help="Inference device (default: auto).")
    arguments = parser.parse_args(argv)

    run_directory = (PROJECT_ROOT / arguments.run_directory).resolve()
    evaluate_run(run_directory, arguments.device)


if __name__ == "__main__":
    main()
