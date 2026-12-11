"""Check that each experiment's training batch fits in GPU memory before a long run.

For each selected experiment and training stage, this builds the detector exactly as
training does, then runs a few forward and backward passes with mixed precision on
synthetic images at the configured batch size and padded input shape. It reports the
peak GPU memory against the card's capacity. No dataset or run folder is needed.
"""

from pathlib import Path
import sys

# Allow both direct script execution and python -m scripts.<command>.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import math

import torch

from scripts.run import CONFIG_PATH, read_training_settings
from src.constants import ACDC_CLASSES
from src.utils import PROJECT_ROOT

# Native frame sizes (width, height) of each dataset.
FRAME_SIZES = {"BDD100K": (1280, 720), "ACDC": (1920, 1080)}
# Upper bound on labeled boxes per image; YOLO's target assigner grows with this.
BOXES_PER_IMAGE = 100
# Stop and warn once peak reserved memory exceeds this share of the card.
SAFE_FRACTION = 0.90


def padded_shape(stage, image_size):
    """Return the (height, width) both trainers feed to the network."""
    width, height = FRAME_SIZES[stage]
    ratio = image_size / max(width, height)
    width, height = round(width * ratio), round(height * ratio)
    return math.ceil(height / 32) * 32, math.ceil(width / 32) * 32


def synthetic_boxes(batch_size, generator):
    """Random normalized (cx, cy, w, h) boxes and class ids for each image."""
    centers = torch.rand(batch_size, BOXES_PER_IMAGE, 2, generator=generator) * 0.8 + 0.1
    sizes = torch.rand(batch_size, BOXES_PER_IMAGE, 2, generator=generator) * 0.15 + 0.01
    classes = torch.randint(0, len(ACDC_CLASSES), (batch_size, BOXES_PER_IMAGE), generator=generator)
    return torch.cat([centers, sizes], dim=2), classes


def build_yolo(settings, device):
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel

    from src.models.IA_YOLO import IADetectionModel, load_yolo_detector

    source = load_yolo_detector(PROJECT_ROOT / settings["checkpoint"]).model
    model_class = IADetectionModel if settings["model"] == "ia_yolo" else DetectionModel
    model = model_class(source.yaml, nc=len(ACDC_CLASSES), verbose=False)
    model.load(source, verbose=False)
    model.args = get_cfg()
    model = model.to(device).train()
    for parameter in model.parameters():
        parameter.requires_grad_(True)

    def step(pixels, boxes, classes):
        batch_size = pixels.shape[0]
        batch = {
            "img": pixels,
            "batch_idx": torch.arange(batch_size, device=device).repeat_interleave(BOXES_PER_IMAGE).float(),
            "cls": classes.reshape(-1, 1).float().to(device),
            "bboxes": boxes.reshape(-1, 4).to(device),
        }
        loss, _ = model.loss(batch)
        return loss.sum()

    return model, step


def build_transformer(settings, device):
    from src.training.train_ViT import load_transformer_detector

    model = load_transformer_detector(settings, ACDC_CLASSES).to(device).train()

    def step(pixels, boxes, classes):
        labels = [
            {"class_labels": image_classes.to(device), "boxes": image_boxes.to(device)}
            for image_boxes, image_classes in zip(boxes, classes)
        ]
        return model(pixel_values=pixels, labels=labels).loss

    return model, step


def probe(experiment, stage, settings, device, steps):
    """Return the peak allocated and reserved memory, in bytes, for one stage."""
    image_size = settings[f"{stage}_image_size"]
    batch_size = settings[f"{stage}_batch_size"]
    height, width = padded_shape(stage, image_size)
    print(f"\n{experiment} | {stage} | batch {batch_size} | input {width}x{height}", flush=True)

    build = build_transformer if settings["model"] in {"rtdetr", "yolos"} else build_yolo
    model, step = build(settings, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6)
    use_amp = settings["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    generator = torch.Generator().manual_seed(settings["seed"])

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(steps):
        pixels = torch.rand(batch_size, 3, height, width, generator=generator).to(device)
        boxes, classes = synthetic_boxes(batch_size, generator)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            loss = step(pixels, boxes, classes)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    peaks = (0, 0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peaks = (torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))
    del model, optimizer, step
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="*", help="Experiment names (default: every configured experiment).")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Experiment configuration file")
    parser.add_argument("--device", default="cuda", help="Device to probe (default: cuda).")
    parser.add_argument("--steps", type=int, default=3, help="Training steps per stage (default: 3).")
    parser.add_argument("--batch-size", type=int, help="Override the batch size for both stages.")
    parser.add_argument("--image-size", type=int, help="Override the image size for both stages (testing only).")
    args = parser.parse_args()

    shared, experiments = read_training_settings(args.config)
    names = args.experiments or list(experiments)
    unknown = [name for name in names if name not in experiments]
    if unknown:
        parser.error(f"Unknown experiment(s): {', '.join(unknown)}")

    device = torch.device(args.device)
    total = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 0
    if total:
        print(f"GPU: {torch.cuda.get_device_name(device)} ({total / 2**30:.1f} GiB)")

    # Training memory does not depend on augmentation, so probe each detector once per stage.
    seen, rows = set(), []
    for name in names:
        settings = {**shared, **experiments[name]}
        stages = ["ACDC"] if settings["ACDC_dataset_only"] else ["BDD100K", "ACDC"]
        for stage in stages:
            if args.batch_size:
                settings[f"{stage}_batch_size"] = args.batch_size
            if args.image_size:
                settings[f"{stage}_image_size"] = args.image_size
            key = (settings["model"], settings["checkpoint"], stage,
                   settings[f"{stage}_batch_size"], settings[f"{stage}_image_size"])
            if key in seen:
                continue
            seen.add(key)
            try:
                allocated, reserved = probe(name, stage, settings, device, args.steps)
                fits = not total or reserved <= SAFE_FRACTION * total
                status = "fits" if fits else f"over {SAFE_FRACTION:.0%} of the GPU"
            except torch.OutOfMemoryError:
                allocated = reserved = float("nan")
                status = "OUT OF MEMORY"
                torch.cuda.empty_cache()
            rows.append((name, stage, settings[f"{stage}_batch_size"], allocated, reserved, status))
            if total:
                print(f"  peak allocated {allocated / 2**30:.1f} GiB | peak reserved {reserved / 2**30:.1f} GiB | {status}")

    print("\n========== Memory summary ==========")
    for name, stage, batch_size, allocated, reserved, status in rows:
        print(f"{name:<34} {stage:<8} batch {batch_size:<3} reserved {reserved / 2**30:6.1f} GiB  {status}")
    if any(row[-1] != "fits" for row in rows):
        print("\nAt least one stage does not fit. Lower ACDC_batch_size or BDD100K_batch_size for "
              "every experiment together so the comparison stays matched.")
        sys.exit(1)


if __name__ == "__main__":
    main()
