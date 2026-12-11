"""Training and validation loops for the RT-DETRv2 detector."""

from copy import copy, deepcopy
import csv
from importlib.util import find_spec
import math
import random

import numpy as np
from ultralytics.data.augment import RandomHSV
from pathlib import Path
from time import perf_counter
from transformers import RTDetrV2ForObjectDetection, YolosImageProcessor
from src.models.yolos import load_yolos_detector
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader
import yaml
from torchmetrics.detection import MeanAveragePrecision
from transformers import RTDetrImageProcessor, get_linear_schedule_with_warmup, set_seed


def read_rtdetr_dataset_config(dataset_yaml):
    """Resolve the exported train and validation splits and their class order."""
    dataset_yaml = Path(dataset_yaml).resolve()
    dataset = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    dataset_root = dataset_yaml.parent / dataset.get("path", ".")
    names = dataset["names"]
    if isinstance(names, dict):
        names = {int(index): name for index, name in names.items()}
        names = [names[index] for index in range(len(names))]
    return dataset_root / dataset["train"], dataset_root / dataset["val"], names


class RTDetrDataset:
    """Read exported images and their YOLO-format labels."""

    def __init__(self, image_directory, processor, image_size, restore=None):
        image_directory = Path(image_directory)
        self.image_paths = sorted(
            path for path in image_directory.glob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not self.image_paths:
            raise ValueError(f"No exported images found in {image_directory}. Run python -m scripts.preprocess first.")
        self.label_directory = image_directory.parent.parent / "labels" / image_directory.name
        self.processor = processor
        self.image_size = image_size
        self.restore = restore
        self.hsv = None
        self.flip_probability = 0.0
        self._cached_images = None

    def __len__(self):
        return len(self.image_paths)

    def cache_images(self, shared=False):
        """Keep prepared RGB images in RAM before converting them to tensors."""
        if self._cached_images is not None:
            return
        if not shared:
            self._cached_images = [self._prepare_image(path) for path in self.image_paths]
            return

        # Pack RGB tensors into shared blocks so spawned workers reuse the same pixels.
        cached = []
        remaining = torch.empty(0, dtype=torch.uint8)
        for path in self.image_paths:
            image, width, height = self._prepare_image(path)
            pixels = torch.from_numpy(np.array(image))
            size = pixels.numel()
            if remaining.numel() < size:
                remaining = torch.empty(max(size, 64 << 20), dtype=torch.uint8).share_memory_()
            view = remaining[:size].view_as(pixels)
            view.copy_(pixels)
            cached.append((view, width, height))
            remaining = remaining[size:]
        self._cached_images = cached

    def _prepare_image(self, image_path):
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        return self.prepare_frame(image)

    def prepare_frame(self, image):
        if self.restore is not None:
            image = self.restore(image)
        width, height = image.size
        scale = self.image_size / max(width, height)
        width = max(1, round(width * scale))
        height = max(1, round(height * scale))
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BILINEAR)

        # Bottom/right padding aligns the feature pyramid without shifting boxes.
        padding = (0, 0, -width % 32, -height % 32)
        image = ImageOps.expand(image, border=padding, fill=(114, 114, 114))
        return image, width, height

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        if self._cached_images is None:
            image, width, height = self._prepare_image(image_path)
        else:
            image, width, height = self._cached_images[index]
            if isinstance(image, torch.Tensor):
                image = Image.fromarray(image.numpy())

        flip = False
        if self.hsv is not None:
            # Keep the right/bottom padding fixed and never modify cached pixels.
            content = image.crop((0, 0, width, height))
            bgr = np.asarray(content)[:, :, ::-1].copy()
            self.hsv.apply_image({"img": bgr})
            content = Image.fromarray(bgr[:, :, ::-1])
            flip = random.random() < self.flip_probability
            image = image.copy()
            image.paste(ImageOps.mirror(content) if flip else content, (0, 0))

        annotations = []
        label_path = self.label_directory / f"{image_path.stem}.txt"
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            class_id, center_x, center_y, box_width, box_height = line.split()
            center_x, center_y, box_width, box_height = map(
                float, (center_x, center_y, box_width, box_height)
            )
            if flip:
                center_x = 1.0 - center_x
            # YOLO's normalized centers become COCO pixel corners and sizes.
            annotations.append({
                "category_id": int(class_id),
                "bbox": [
                    (center_x - box_width / 2) * width,
                    (center_y - box_height / 2) * height,
                    box_width * width,
                    box_height * height,
                ],
                "area": box_width * width * box_height * height,
                "iscrowd": 0,
            })

        encoded = self.processor(
            images=image,
            annotations={"image_id": index, "annotations": annotations},
            do_resize=False,
            do_pad=False,
            return_tensors="pt",
        )
        return {
            "pixel_values": encoded["pixel_values"][0],
            "labels": encoded["labels"][0],
            "image_size": (width, height),
        }


def collate_rtdetr(examples):
    """Stack image tensors and retain the labels and unpadded size of each image."""
    return {
        "pixel_values": torch.stack([example["pixel_values"] for example in examples]),
        "labels": [example["labels"] for example in examples],
        "image_sizes": [example["image_size"] for example in examples],
    }


def load_rtdetr_model(checkpoint, class_names):
    """Load the pretrained detector and reuse the class rows shared with ACDC."""

    source = RTDetrV2ForObjectDetection.from_pretrained(checkpoint)
    config = deepcopy(source.config)
    config.id2label = dict(enumerate(class_names))
    config.label2id = {name: index for index, name in config.id2label.items()}

    # Build positions and anchors for the actual rectangular input.
    config.eval_size = None
    config.anchor_image_size = None
    model = RTDetrV2ForObjectDetection.from_pretrained(
        checkpoint, config=config, ignore_mismatched_sizes=True
    )

    source_ids = {name.casefold(): int(index) for index, name in source.config.id2label.items()}
    if "motorbike" in source_ids:
        source_ids.setdefault("motorcycle", source_ids["motorbike"])

    source_heads = [source.model.enc_score_head, *source.model.decoder.class_embed, *source.class_embed]
    target_heads = [model.model.enc_score_head, *model.model.decoder.class_embed, *model.class_embed]
    with torch.no_grad():
        for target_id, name in enumerate(class_names):
            source_id = source_ids.get(name.casefold())
            if source_id is None:
                continue
            for target_head, source_head in zip(target_heads, source_heads, strict=True):
                target_head.weight[target_id].copy_(source_head.weight[source_id])
                target_head.bias[target_id].copy_(source_head.bias[source_id])
            model.model.denoising_class_embed.weight[target_id].copy_(
                source.model.denoising_class_embed.weight[source_id]
            )
        model.model.denoising_class_embed.weight[-1].copy_(source.model.denoising_class_embed.weight[-1])

    return model


def train_loop(loader, model, optimizer, scheduler, scaler, device, settings):
    """Train one epoch and return the average loss per image."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulation = settings["effective_batch_size"] // settings["batch_size"]
    total_loss = 0.0
    images_seen = 0

    for step, batch in enumerate(loader):
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        labels = [
            {name: value.to(device, non_blocking=True) for name, value in target.items()}
            for target in batch["labels"]
        ]
        image_count = len(labels)

        # Weight each batch by its share of the current accumulation window.
        window_start = (step // accumulation) * accumulation * loader.batch_size
        window_end = min(window_start + accumulation * loader.batch_size, len(loader.dataset))
        window_images = window_end - window_start
        with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            loss = model(pixel_values=pixels, labels=labels).loss

        loss_value = loss.detach().item()
        if not math.isfinite(loss_value):
            raise RuntimeError(f"Non-finite detection loss at batch {step + 1}.")
        scaler.scale(loss * image_count / window_images).backward()

        if (step + 1) % accumulation == 0 or step + 1 == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"])
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss_value * image_count
        images_seen += image_count
        if step % 100 == 0:
            print(f"  Batch loss: {loss_value:.4f} | Images: {images_seen:,}/{len(loader.dataset):,}")

    return total_loss / images_seen


def clip_rtdetr_detections(detection, width, height):
    """Clip decoded boxes to the unpadded image and remove boxes with no area."""
    boxes = detection["boxes"].detach().to(device="cpu", dtype=torch.float32).clone()
    boxes[:, 0::2].clamp_(0, width)
    boxes[:, 1::2].clamp_(0, height)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return {
        "boxes": boxes[valid],
        "labels": detection["labels"].detach().to(device="cpu", dtype=torch.int64)[valid],
        "scores": detection["scores"].detach().to(device="cpu", dtype=torch.float32)[valid],
    }


@torch.inference_mode()
def eval_loop(loader, model, processor, metric, device, *, compute_loss=False):
    """Score a split in inference mode, optionally averaging loss over its images."""
    from torchvision.ops import box_convert

    model.eval()
    metric.reset()
    loss_sum = 0.0
    images_seen = 0
    for batch in loader:
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        labels = None
        if compute_loss:
            labels = [
                {name: value.to(device, non_blocking=True) for name, value in target.items()}
                for target in batch["labels"]
            ]
        outputs = model(pixel_values=pixels, labels=labels)
        if compute_loss:
            loss_sum += outputs.loss.item() * len(pixels)
            images_seen += len(pixels)
        # Decode against the padded canvas before clipping to the real image.
        padded_sizes = torch.stack([label["orig_size"] for label in batch["labels"]])
        predictions = processor.post_process_object_detection(
            outputs, threshold=0.0, target_sizes=padded_sizes.to(device)
        )

        targets = []
        for label, size in zip(batch["labels"], padded_sizes, strict=True):
            height, width = size.tolist()
            boxes = box_convert(label["boxes"], in_fmt="cxcywh", out_fmt="xyxy")
            boxes = boxes * boxes.new_tensor([width, height, width, height])
            targets.append({"boxes": boxes, "labels": label["class_labels"]})
        predictions = [
            clip_rtdetr_detections(detection, width, height)
            for detection, (width, height) in zip(predictions, batch["image_sizes"], strict=True)
        ]
        metric.update(predictions, targets)

    scores = metric.compute()
    metric.reset()
    return float(scores["map"]), float(scores["map_50"]), loss_sum / images_seen if compute_loss else None


def save_training_plot(history, path):
    """Save the training loss and validation mAP curves."""
    from matplotlib import pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history])
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Training loss")
    axes[1].plot(epochs, [row["val_map50_95"] for row in history])
    axes[1].set(xlabel="Epoch", ylabel="AP (0–1)", title="Validation mAP50–95")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def load_transformer_detector(settings, class_names):
    if settings["model"] == "yolos":
        return load_yolos_detector(settings["checkpoint"], class_names)
    return load_rtdetr_model(settings["checkpoint"], class_names)


def train_transformer_detector(settings, dataset_yaml, run_directory, previews=None):
    """Fine-tune a transformer detector and return the best validation checkpoint directory."""
    required_packages = ("transformers", "torchmetrics", "pycocotools")
    missing = [package for package in required_packages if find_spec(package) is None]
    if missing:
        raise ModuleNotFoundError(f"Transformer training requires: {', '.join(missing)}")

    if settings["optimizer"].lower() != "adamw":
        raise ValueError("The transformer trainer supports AdamW.")

    requested_device = settings["device"]
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested_device)
    use_cuda = device.type == "cuda"
    set_seed(settings["seed"], deterministic=settings["deterministic"])

    train_images, val_images, class_names = read_rtdetr_dataset_config(dataset_yaml)
    processor_type = YolosImageProcessor if settings["model"] == "yolos" else RTDetrImageProcessor
    processor = processor_type.from_pretrained(
        settings["checkpoint"], do_resize=False, do_pad=False
    )
    train_dataset = RTDetrDataset(train_images, processor, settings["image_size"])
    val_dataset = RTDetrDataset(val_images, processor, settings["image_size"])
    workers = settings["dataloader_workers"]
    if settings["cache"] in (True, "ram"):
        print(f"Caching prepared images in RAM ({workers} loader workers).")
        train_dataset.cache_images(shared=workers > 0)
        val_dataset.cache_images(shared=workers > 0)

    # Share the image cache while measuring training mAP on unaugmented inputs.
    train_eval_dataset = copy(train_dataset) if settings.get("compute_training_map", False) else None
    if settings["augmentation"]:
        recipe = settings["augmentation_settings"]
        unsupported = recipe.keys() - {"hsv_h", "hsv_s", "hsv_v", "fliplr"}
        if unsupported:
            raise ValueError(f"Unsupported training augmentations: {sorted(unsupported)}")
        train_dataset.hsv = RandomHSV(recipe.get("hsv_h", 0), recipe.get("hsv_s", 0), recipe.get("hsv_v", 0))
        train_dataset.flip_probability = recipe.get("fliplr", 0)

    loader_options = {
        "batch_size": settings["batch_size"],
        "num_workers": workers,
        "collate_fn": collate_rtdetr,
        "pin_memory": use_cuda,
    }
    generator = torch.Generator().manual_seed(settings["seed"])
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **loader_options)
    train_eval_loader = None
    if train_eval_dataset is not None:
        train_eval_loader = DataLoader(train_eval_dataset, shuffle=False,
                                      generator=torch.Generator().manual_seed(settings["seed"]), **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)
    metric = MeanAveragePrecision(box_format="xyxy")

    model = load_transformer_detector(settings, class_names).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    accumulation = settings["effective_batch_size"] // settings["batch_size"]
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    warmup_epochs = settings.get("warmup_epochs", 3.0)
    if not math.isfinite(warmup_epochs) or warmup_epochs < 0:
        raise ValueError("warmup_epochs must be finite and nonnegative.")
    warmup_steps = round(warmup_epochs * updates_per_epoch)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=updates_per_epoch * settings["epochs"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and settings["amp"])

    print(f"Training device: {device}")
    print(f"Training images: {len(train_dataset):,} | Validation images: {len(val_dataset):,}")
    print(f"Learning-rate warmup: {warmup_epochs:g} epochs, {warmup_steps:,} optimizer updates "
          f"({updates_per_epoch:,} updates per epoch).")
    best_checkpoint = run_directory / "best_model"
    best_map, stale_epochs, history = -1.0, 0, []
    columns = ("epoch", "train_loss", "train_map50_95", "val_loss", "val_map50_95", "val_map50", "learning_rate", "epoch_seconds")
    with (run_directory / "training.csv").open("w", newline="", encoding="utf-8") as log:
        writer = csv.DictWriter(log, fieldnames=columns)
        writer.writeheader()
        for epoch in range(1, settings["epochs"] + 1):
            started_at = perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            print(f"\n{settings['model']} | Epoch {epoch}/{settings['epochs']}")
            loss = train_loop(train_loader, model, optimizer, scheduler, scaler, device, settings)
            val_map, val_map50, val_loss = eval_loop(val_loader, model, processor, metric, device, compute_loss=True)
            train_map = None
            if train_eval_loader is not None:
                train_map, _, _ = eval_loop(train_eval_loader, model, processor, metric, device)
            if not math.isfinite(val_map) or val_map < 0:
                raise RuntimeError("Validation mAP is undefined. Check the exported validation labels.")

            if val_map > best_map:
                best_map, stale_epochs = val_map, 0
                model.save_pretrained(best_checkpoint)
                processor.save_pretrained(best_checkpoint)
            else:
                stale_epochs += 1

            row = {
                "epoch": epoch,
                "train_loss": loss,
                "train_map50_95": train_map,
                "val_loss": val_loss,
                "val_map50_95": val_map,
                "val_map50": val_map50,
                "learning_rate": learning_rate,
                "epoch_seconds": perf_counter() - started_at,
            }
            if previews is not None:
                previews.save(epoch)
            history.append(row)
            writer.writerow(row)
            log.flush()
            print(f"  Loss: {loss:.4f} | Validation mAP50–95: {val_map:.2%} | Best: {best_map:.2%}")
            if settings["patience"] and stale_epochs >= settings["patience"]:
                print("Early stopping: validation mAP has stopped improving.")
                break

    if settings["plots"]:
        save_training_plot(history, run_directory / "training_curves.png")
    return best_checkpoint.resolve()
