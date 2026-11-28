"""Detection metrics: mAP50-95, mAP50, mAP75 and recall overall, per class and per weather."""

import csv

# COCO thresholds: mAP50-95 averages AP over IoU 0.50, 0.55, ..., 0.95.
IOU_THRESHOLDS = [round(0.50 + 0.05 * step, 2) for step in range(10)]
SCORE_THRESHOLD = 0.001
COLUMNS = ("map50_95", "map50", "map75", "recall100")


def compute_average_precision(predictions, targets, weather_groups, class_names):
    """Compute detection scores overall, per class and per weather condition.

    Returns rows of ``(group, name, image_count, scores)``. ``scores`` maps each of ``COLUMNS`` to a
    fraction (``map50_95``: AP averaged over IoU 0.50-0.95; ``map50``/``map75``: AP at one IoU;
    ``recall100``: average recall with up to 100 detections per image). A value is -1.0 when undefined.
    """
    from torchmetrics.detection import MeanAveragePrecision

    def run(image_names, thresholds, class_metrics=False):
        metric = MeanAveragePrecision(
            box_format="xyxy", iou_thresholds=thresholds, class_metrics=class_metrics
        )
        metric.update(
            [predictions[name] for name in image_names],
            [targets[name] for name in image_names],
        )
        return metric.compute()

    def group_scores(image_names):
        if not image_names:
            return dict.fromkeys(COLUMNS, -1.0)
        result = run(image_names, IOU_THRESHOLDS)
        return {
            "map50_95": result["map"].item(),
            "map50": result["map_50"].item(),
            "map75": result["map_75"].item(),
            "recall100": result["mar_100"].item(),
        }

    all_names = list(targets)
    rows = [("overall", "all", len(all_names), group_scores(all_names))]

    # Per-class AP: one pass over the full IoU range and one at IoU 0.50.
    def per_class(result, key):
        return dict(zip(
            result["classes"].reshape(-1).tolist(), result[key].reshape(-1).tolist(), strict=True,
        ))

    full = run(all_names, IOU_THRESHOLDS, class_metrics=True)
    class_map = per_class(full, "map_per_class")
    class_recall = per_class(full, "mar_100_per_class")
    class_map50 = per_class(run(all_names, [0.5], class_metrics=True), "map_per_class")
    class_map75 = per_class(run(all_names, [0.75], class_metrics=True), "map_per_class")
    for class_id, class_name in enumerate(class_names):
        image_count = sum(bool((target["labels"] == class_id).any()) for target in targets.values())
        rows.append(("class", class_name, image_count, {
            "map50_95": class_map.get(class_id, -1.0),
            "map50": class_map50.get(class_id, -1.0),
            "map75": class_map75.get(class_id, -1.0),
            "recall100": class_recall.get(class_id, -1.0),
        }))

    for weather, image_names in weather_groups.items():
        rows.append(("weather", weather, len(image_names), group_scores(image_names)))

    return rows


def format_average_precision(rows):
    """Plain-text table of the rows from ``compute_average_precision``."""
    header = f"{'group':<9}{'name':<12}{'images':>7}{'mAP50-95':>10}{'mAP50':>8}{'mAP75':>8}{'recall':>8}"
    lines = [header, "-" * len(header)]
    for group, name, image_count, scores in rows:
        cells = "".join(
            f"{scores[column]:>{width}.1%}" if scores[column] >= 0 else f"{'n/a':>{width}}"
            for column, width in zip(COLUMNS, (10, 8, 8, 8))
        )
        lines.append(f"{group:<9}{name:<12}{image_count:>7,}{cells}")
    return "\n".join(lines)


def save_average_precision(rows, output_directory):
    """Write the scores as fractions, with a blank entry when a value is undefined."""
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / "average_precision.csv"
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["group", "name", "images", *COLUMNS])
        for group, name, image_count, scores in rows:
            writer.writerow([
                group, name, image_count,
                *(f"{scores[column]:.6f}" if scores[column] >= 0 else "" for column in COLUMNS),
            ])
    return output_path


def eval_loop(loader, model, processor, metric, device):
    """Calculate RT-DETR validation AP using one coordinate space for both sets of boxes."""
    import torch
    from torchvision.ops import box_convert

    model.eval()
    metric.reset()
    with torch.inference_mode():
        for batch in loader:
            pixels = batch["pixel_values"].to(device, non_blocking=True)
            arguments = {"pixel_values": pixels}
            if getattr(model, "ia_frontend", None) is not None and "fog" in batch:
                arguments["fog_mask"] = batch["fog"].to(device, non_blocking=True)
            outputs = model(**arguments)
            sizes = torch.stack([label["orig_size"] for label in batch["labels"]])
            predictions = processor.post_process_object_detection(
                outputs, threshold=0.0, target_sizes=sizes.to(device)
            )

            targets = []
            for label, size in zip(batch["labels"], sizes, strict=True):
                height, width = size.tolist()
                boxes = box_convert(label["boxes"], in_fmt="cxcywh", out_fmt="xyxy")
                boxes = boxes * boxes.new_tensor([width, height, width, height])
                targets.append({"boxes": boxes, "labels": label["class_labels"]})
            predictions = [
                {name: value.detach().cpu() for name, value in detection.items()}
                for detection in predictions
            ]
            metric.update(predictions, targets)

        scores = metric.compute()
    return float(scores["map"]), float(scores["map_50"])
