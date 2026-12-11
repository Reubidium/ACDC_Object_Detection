"""Evaluate the best checkpoint from one ACDC run on the held-out test split."""

from pathlib import Path
import sys

# Allow both direct script execution and python -m scripts.<command>.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.terminal_log import print_results, terminal_log

import argparse
import csv
import json
import math
from time import perf_counter_ns

import cv2
import numpy as np

from PIL import Image
import torch
import yaml
from torchmetrics.detection import MeanAveragePrecision

from src.constants import ACDC_CROWD_ANNOTATIONS_FILENAME, ACDC_WEATHERS
from src.utils import PROJECT_ROOT

IOU_THRESHOLDS = [threshold / 100 for threshold in range(50, 91, 5)]
SCORE_THRESHOLD = 0.001


def load_run_configuration(run_directory):
    """Read the dataset and checkpoint paths recorded by run.py."""
    configuration_path = run_directory / "configuration.json"
    configuration = json.loads(configuration_path.read_text(encoding="utf-8"))

    checkpoint_path = configuration.get("best_checkpoint")
    if not checkpoint_path:
        raise ValueError(f"No best checkpoint recorded in {configuration_path}. Finish training first.")
    checkpoint = resolve_configuration_path(checkpoint_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Best checkpoint not found at {checkpoint}")

    dataset_yaml = resolve_configuration_path(configuration["dataset_yaml"])
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found at {dataset_yaml}. Run python -m scripts.preprocess first.")

    return configuration, checkpoint, dataset_yaml


def resolve_configuration_path(path):
    """Resolve a saved path from the project root, preserving legacy absolute paths."""
    path = Path(str(path).replace("\\", "/"))
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_test_data(dataset_yaml):
    """Load individual boxes and crowd regions for the exported test images."""
    dataset = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    dataset_root = dataset_yaml.parent / dataset.get("path", ".")
    image_directory = dataset_root / dataset["test"]
    label_directory = image_directory.parent.parent / "labels" / image_directory.name
    class_names = dataset["names"]
    if isinstance(class_names, dict):
        class_names = [name for _, name in sorted(class_names.items(), key=lambda entry: int(entry[0]))]

    image_paths = sorted(image_directory.glob("*.png"))
    if not image_paths:
        raise ValueError(f"No test PNGs found in {image_directory}. Run python -m scripts.preprocess first.")

    crowd_path = dataset_yaml.parent / ACDC_CROWD_ANNOTATIONS_FILENAME
    if not crowd_path.is_file():
        raise FileNotFoundError(
            f"Crowd annotations not found at {crowd_path}. "
            "Rerun python -m scripts.preprocess --dataset acdc to generate them."
        )
    crowd_annotations = json.loads(crowd_path.read_text(encoding="utf-8"))
    if crowd_annotations.keys() - {path.name for path in image_paths}:
        raise ValueError(f"{crowd_path} contains filenames outside the exported ACDC test split.")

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

        iscrowd = [0] * len(boxes)
        for obj in crowd_annotations.get(image_path.name, []):
            boxes.append(obj["bbox"])
            labels.append(obj["class_id"])
            iscrowd.append(1)

        targets[image_path.name] = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "iscrowd": torch.tensor(iscrowd, dtype=torch.int64),
        }

    return image_paths, targets, weather_groups, class_names


def make_yolo_predictor(checkpoint, image_size, device, class_names):
    from src.models.IA_YOLO import load_yolo_detector
    from ultralytics.utils import nms, ops

    yolo = load_yolo_detector(checkpoint)
    if yolo.names != dict(enumerate(class_names)):
        raise ValueError("The saved YOLO class order does not match the dataset YAML.")
    model = yolo.model.to(device).float().eval().fuse(verbose=False)
    stride = max(32, int(model.stride.max()))

    def predict(frame):
        width, height = frame.size
        # Match Ultralytics rectangular validation: long-side resize, then half-stride padding.
        ratio = image_size / max(width, height)
        w = min(image_size, math.ceil(width * ratio))
        h = min(image_size, math.ceil(height * ratio))
        pixels = np.asarray(frame)
        if (w, h) != frame.size:
            pixels = cv2.resize(pixels, (w, h), interpolation=cv2.INTER_LINEAR)
        pw = math.ceil(width * ratio / stride + 0.5) * stride - w
        ph = math.ceil(height * ratio / stride + 0.5) * stride - h
        left, top = pw // 2, ph // 2
        pixels = cv2.copyMakeBorder(pixels, top, ph - top, left, pw - left,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0).to(device).float() / 255
        detections = nms.non_max_suppression(model(tensor), SCORE_THRESHOLD, 0.7,
                                              multi_label=True, max_det=300)[0]
        boxes = ops.scale_boxes(tensor.shape[2:], detections[:, :4].clone(), (height, width),
                                ratio_pad=((h / height, w / width), (left, top)))
        return {"boxes": boxes.cpu(), "labels": detections[:, 5].long().cpu(),
                "scores": detections[:, 4].cpu()}

    return predict


def make_transformer_predictor(checkpoint, image_paths, image_size, device, class_names, model_type):
    """Predict on the held-out images and return boxes in original image pixels."""
    from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection, YolosImageProcessor, YolosForObjectDetection

    from src.training.train_ViT import RTDetrDataset, clip_rtdetr_detections

    processor_cls, model_cls = (YolosImageProcessor, YolosForObjectDetection) if model_type == "yolos" else (RTDetrImageProcessor, RTDetrV2ForObjectDetection)
    processor = processor_cls.from_pretrained(checkpoint, local_files_only=True)
    model = model_cls.from_pretrained(checkpoint, local_files_only=True)
    model_class_names = {int(index): name for index, name in model.config.id2label.items()}
    if model_class_names != dict(enumerate(class_names)):
        raise ValueError("The saved detector class order does not match the dataset YAML.")
    model = model.to(device).eval()
    dataset = RTDetrDataset(image_paths[0].parent, processor, image_size)

    def predict(frame):
        original_width, original_height = frame.size
        image, resized_width, resized_height = dataset.prepare_frame(frame)

        # The detector predicts against the padded canvas used during training.
        inputs = processor(images=image, do_resize=False, do_pad=False, return_tensors="pt")
        target_sizes = torch.tensor([[image.height, image.width]], device=device)
        with torch.inference_mode():
            outputs = model(pixel_values=inputs["pixel_values"].to(device))
            detections = processor.post_process_object_detection(
                outputs, threshold=SCORE_THRESHOLD, target_sizes=target_sizes
            )[0]

        clipped = clip_rtdetr_detections(detections, resized_width, resized_height)
        # Undo the resize to match test labels in original image pixels.
        clipped["boxes"][:, 0::2].mul_(original_width / resized_width)
        clipped["boxes"][:, 1::2].mul_(original_height / resized_height)
        return clipped

    return predict


def compute_average_precision(predictions, targets, weather_groups, class_names):
    """Compute overall, per-class, and per-weather AP scores."""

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
    rows.append(("overall", "all", len(targets), scores["map"].item()))

    individual_labels = [
        target["labels"][target["iscrowd"] == 0] if "iscrowd" in target else target["labels"]
        for target in targets.values()
    ]
    for class_id, class_name in enumerate(class_names):
        ap = class_ap.get(class_id, -1.0)
        image_count = sum(bool((labels == class_id).any()) for labels in individual_labels)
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
        elif model_type not in {"rtdetr", "yolos"} and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    image_paths, targets, weather_groups, class_names = load_test_data(dataset_yaml)
    print(
        "\n========== Test Evaluation ==========\n"
        f"  Experiment:       {configuration['experiment']}\n"
        f"  Best checkpoint:  {checkpoint}\n"
        f"  Test images:      {len(image_paths):,}\n"
        f"  Image size:       {settings['image_size']}\n"
        f"  Device:           {device}\n"
        "  IoU thresholds:   0.50 to 0.90 in steps of 0.05\n"
        "====================================="
    )

    device = torch.device(f"cuda:{device}" if str(device).isdecimal() else device)
    if model_type in {"yolo", "ia_yolo"}:
        detector = make_yolo_predictor(checkpoint, settings["image_size"], device, class_names)
    elif model_type in {"rtdetr", "yolos"}:
        detector = make_transformer_predictor(checkpoint, image_paths, settings["image_size"], device, class_names, model_type)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    from src.models.onerestore import load_restorer
    restore = load_restorer(settings, device)

    @torch.inference_mode()
    def predict(frame):
        return detector(restore(frame) if restore else frame)

    predictions = {}
    for path in image_paths:
        with Image.open(path) as source:
            predictions[path.name] = predict(source.convert("RGB"))

    if predictions.keys() != targets.keys():
        raise ValueError("The checkpoint must be evaluated on every image in the exported test split.")

    rows = compute_average_precision(predictions, targets, weather_groups, class_names)
    output_path = save_average_precision(rows, run_directory / "evaluation")
    print(f"Test AP saved to {output_path}", flush=True)
    benchmark_latency(predict, image_paths, device, settings, output_path.parent)


def benchmark_latency(predict, paths, device, settings, directory):
    """Time one decoded RGB frame through final CPU detections, after warm-up."""
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    summary = directory / "latency.csv"
    details = directory / "latency_per_image.csv"
    summary.unlink(missing_ok=True)
    details.unlink(missing_ok=True)
    warmup = min(10, len(paths))
    for path in paths[:warmup]:
        with Image.open(path) as source:
            predict(source.convert("RGB"))

    measurements = []
    for path in paths:
        with Image.open(path) as source:
            frame = source.convert("RGB")
        synchronize()
        start = perf_counter_ns()
        detections = predict(frame)
        synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        measurements.append((path.name, elapsed))
        del detections

    times = [ms for _, ms in measurements]
    with details.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "latency_ms"])
        writer.writerows(measurements)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    row = dict(images=len(times), batch_size=1, warmup_images=warmup, device=str(device),
               hardware=hardware, image_size=settings["image_size"], precision="float32",
               mean_ms=float(np.mean(times)), median_ms=float(np.median(times)),
               p95_ms=float(np.percentile(times, 95)))
    with summary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(f"Mean latency: {row['mean_ms']:.2f} ms/image ({summary})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, help="Directory containing configuration.json.")
    parser.add_argument("--device", default="auto", help="Inference device (default: auto).")
    arguments = parser.parse_args()

    run_directory = (PROJECT_ROOT / arguments.run_directory).resolve()
    if not run_directory.is_dir():
        parser.error(f"Run directory does not exist: {run_directory}")
    output = run_directory / "evaluation"
    with terminal_log(output / "evaluation.txt"):
        evaluate_run(run_directory, arguments.device)
        print_results(output / "average_precision.csv")
        print_results(output / "latency.csv")


if __name__ == "__main__":
    main()
