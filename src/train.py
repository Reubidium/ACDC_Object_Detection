"""Train configured ACDC experiments (YOLO, IA-YOLO, RT-DETR) and save their run configurations.

Usage:
    python -m src.train --config configs/primary.yaml ia_yolo
    python -m src.train --config configs/primary.yaml --all
    python -m src.train --config configs/vit_baseline.yaml rtdetr
    python -m src.train ia_yolo --epochs 3        # short test run
"""

import argparse
import csv
from datetime import datetime
from importlib.util import find_spec
import json
import math
from pathlib import Path
from time import perf_counter

from .data import ACDC_CLASSES, YOLO_DATASET_PATH
from .utils import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config, save_training_plot, select_device

RUNS_ROOT = PROJECT_ROOT / "runs"


# ---------------------------------------------------------------------------
# Configuration handling
# ---------------------------------------------------------------------------


def read_training_settings(config_path=DEFAULT_CONFIG_PATH):
    """Load shared settings and the overrides for each named experiment."""
    config = load_config(config_path)
    shared = config.get("shared")
    experiments = config.get("experiments")

    if not isinstance(shared, dict):
        raise ValueError(f"{config_path} must contain a shared settings mapping.")
    if not isinstance(experiments, dict) or not experiments:
        raise ValueError(f"{config_path} must define at least one experiment.")

    for name, overrides in experiments.items():
        if not name or name in {".", ".."} or Path(name).name != name:
            raise ValueError(f"Invalid experiment name: {name!r}. Use a single folder name.")
        if not isinstance(overrides, dict):
            raise ValueError(f"Settings for {name!r} must be a mapping.")

    return shared, experiments


def validate_batch_settings(settings):
    """Check that gradient accumulation divides evenly."""
    batch_size = settings["batch_size"]
    effective_batch_size = settings["effective_batch_size"]
    if batch_size < 1 or effective_batch_size < batch_size or effective_batch_size % batch_size:
        raise ValueError("effective_batch_size must be a positive multiple of batch_size.")


def create_run_directory(experiment_name):
    """Create a new timestamped folder under the selected experiment."""
    current_time = datetime.now().astimezone()
    timestamp = current_time.strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_directory = RUNS_ROOT / experiment_name / timestamp
    run_directory.mkdir(parents=True)
    return run_directory, current_time.isoformat()


def save_run_configuration(run_directory, configuration):
    """Save the merged settings and the checkpoint path when available."""
    configuration_path = run_directory / "configuration.json"
    with configuration_path.open("w", encoding="utf-8") as file:
        json.dump(configuration, file, indent=2)
        file.write("\n")


def print_training_configuration(configuration, run_directory, shared, class_count):
    """Print the dataset, model, and training settings before launching a run."""
    settings = configuration["settings"]
    dataset_yaml = Path(configuration["dataset_yaml"])
    data_directory = dataset_yaml.parent
    image_counts = {}
    for split in ("train", "val", "test"):
        images = data_directory / "images" / split
        image_counts[split] = (
            f"{sum(1 for path in images.glob('*.png') if path.is_file()):,}"
            if images.is_dir()
            else "Unavailable"
        )

    train_split = shared.get("train_split", 0.8)
    augmentation = "Enabled" if settings.get("augmentation") else "Disabled"
    print(
        "\n========== Training Configuration ==========\n"
        f"Run directory: {run_directory}\n"
        "\nDataset parameters\n"
        f"  Data directory:                {data_directory}\n"
        f"  Dataset YAML:                  {dataset_yaml}\n"
        f"  Exported training images:      {image_counts['train']}\n"
        f"  Exported validation images:    {image_counts['val']}\n"
        f"  Exported test images:          {image_counts['test']}\n"
        f"  Configured split seed:         {shared.get('seed', 8)}\n"
        f"  Configured training split:     {train_split:.1%}\n"
        f"  Configured validation split:   {1 - train_split:.1%}\n"
        f"  Configured image size:         {settings['image_size']}\n"
        f"  Number of classes:             {class_count}\n"
        "\nModel parameters\n"
        f"  Experiment:                    {configuration['experiment']}\n"
        f"  Model type:                    {settings['model']}\n"
        f"  Initial checkpoint:            {settings['checkpoint']}\n"
        "\nTraining parameters\n"
        f"  Batch size:                    {settings['batch_size']}\n"
        f"  Maximum epochs:                {settings['epochs']}\n"
        f"  Early stopping patience:       {settings.get('patience', 'Trainer default')}\n"
        f"  Learning rate:                 {settings.get('learning_rate', 'Trainer default')}\n"
        f"  Optimizer:                     {settings.get('optimizer', 'Trainer default')}\n"
        f"  Weight decay:                  {settings.get('weight_decay', 'Trainer default')}\n"
        f"  Augmentation:                  {augmentation}\n"
        f"  Training random seed:          {settings['seed']}\n"
        f"  Device:                        {settings.get('device', 'Set by trainer')}\n"
        "\nData loading parameters\n"
        f"  Workers:                       {settings.get('dataloader_workers', 'Trainer default')}\n"
        f"  Prefetch factor:               {settings.get('prefetch_factor', 'Trainer default')}\n"
        "============================================"
    )


# ---------------------------------------------------------------------------
# YOLO / IA-YOLO
# ---------------------------------------------------------------------------


def get_yolo_augmentation_arguments(settings):
    """Start with identity transforms, then apply the selected augmentation recipe."""
    training_settings = {
        arg: 0.0
        for arg in (
            "degrees", "translate", "scale", "shear", "perspective",
            "hsv_h", "hsv_s", "hsv_v", "flipud", "fliplr",
            "mosaic", "mixup", "cutmix", "copy_paste", "bgr",
        )
    }
    if settings["augmentation"]:
        recipe = settings["augmentation_settings"]
        # These transforms work with rectangular batches at native resolution
        allowed = {"hsv_h", "hsv_s", "hsv_v", "flipud", "fliplr"}
        unsupported = recipe.keys() - allowed
        if unsupported:
            raise ValueError(f"Unsupported augmentation options: {', '.join(sorted(unsupported))}")
        training_settings.update(recipe)

    # An empty list also disables optional default Albumentations transforms
    training_settings["augmentations"] = []
    return training_settings


def create_yolo_training_arguments(settings, dataset_yaml, run_directory, device):
    """Translate shared experiment settings into Ultralytics training arguments."""
    arguments = {
        "data": str(dataset_yaml),
        "imgsz": settings["image_size"],
        "batch": settings["batch_size"],
        "nbs": settings["effective_batch_size"],
        "epochs": settings["epochs"],
        "patience": settings["patience"],
        "optimizer": settings["optimizer"],
        "lr0": settings["learning_rate"],
        "weight_decay": settings["weight_decay"],
        "seed": settings["seed"],
        "deterministic": settings["deterministic"],
        "device": device,
        "amp": settings["amp"] and (device.startswith("cuda") or device.isdecimal()),
        "workers": settings["dataloader_workers"],
        "cache": settings["cache"],
        "plots": settings["plots"],
        "rect": True,
        "save": True,
        "val": True,
        "project": str(run_directory.parent),
        "name": run_directory.name,
        "exist_ok": True,
    }
    arguments.update(get_yolo_augmentation_arguments(settings))
    return arguments


def train_yolo(settings, dataset_yaml, run_directory):
    """Fine-tune plain YOLO or YOLO with the learned image adjustment module."""
    from ultralytics import YOLO

    from .models.ia_yolo import IATrainer
    from .utils import TrainingPreviews

    device = select_device(settings["device"])
    arguments = create_yolo_training_arguments(settings, dataset_yaml, run_directory, device)
    model = YOLO(settings["checkpoint"], task="detect")

    if settings["model"] == "ia_yolo":
        arguments["trainer"] = IATrainer
        preview_every = settings.get("preview_every", 0)
        if preview_every:
            TrainingPreviews(every=preview_every, show=False).attach(model)

    print(f"Training device: {device}")
    model.train(**arguments)
    return Path(model.trainer.best).resolve()


# ---------------------------------------------------------------------------
# RT-DETR (ViT baseline)
# ---------------------------------------------------------------------------


def train_loop(loader, model, optimizer, scheduler, scaler, device, settings):
    """Train one epoch and return the average loss per image."""
    import torch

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
            raise RuntimeError(f"Non-finite RT-DETR loss at batch {step + 1}.")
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


def train_rtdetr(settings, dataset_yaml, run_directory):
    """Fine-tune RT-DETRv2 and return the best validation checkpoint directory."""
    required_packages = ("transformers", "torchmetrics", "pycocotools")
    missing = [package for package in required_packages if find_spec(package) is None]
    if missing:
        raise ModuleNotFoundError(f"RT-DETR training requires: {', '.join(missing)}")

    import torch
    from torch.utils.data import DataLoader
    from torchmetrics.detection import MeanAveragePrecision
    from transformers import RTDetrImageProcessor, get_linear_schedule_with_warmup, set_seed

    from .data import (
        RTDetrDataset,
        collate_rtdetr,
        fog_oversample_weights,
        read_rtdetr_augmentation_settings,
        read_rtdetr_dataset_config,
        weather_condition_from_filename,
    )
    from .metrics import eval_loop
    from .models.rtdetr import load_rtdetr_model

    if settings["optimizer"].lower() != "adamw":
        raise ValueError("The RT-DETR trainer supports AdamW.")
    train_augmentation = read_rtdetr_augmentation_settings(settings)
    fog_oversample = float(settings.get("fog_oversample", 1.0))
    if fog_oversample < 1:
        raise ValueError("fog_oversample must be >= 1.")

    device = torch.device(select_device(settings["device"], allow_mps=False))
    use_cuda = device.type == "cuda"
    set_seed(settings["seed"], deterministic=settings["deterministic"])
    print(f"Selected device: {device}", flush=True)

    print("Listing exported images…", flush=True)
    train_images, val_images, class_names = read_rtdetr_dataset_config(dataset_yaml)
    print(f"Loading image processor from {settings['checkpoint']}…", flush=True)
    processor = RTDetrImageProcessor.from_pretrained(
        settings["checkpoint"], do_resize=False, do_pad=False
    )
    print("Building datasets (sorting image paths can take a minute on large exports)…", flush=True)
    train_dataset = RTDetrDataset(
        train_images, processor, settings["image_size"], augmentation=train_augmentation
    )
    val_dataset = RTDetrDataset(val_images, processor, settings["image_size"])
    if train_augmentation:
        conditions = ",".join(train_augmentation["color_jitter_conditions"]) or "(none)"
        print(
            f"Train augmentation: fliplr={train_augmentation['fliplr']}, "
            f"scale={train_augmentation['scale']}, "
            f"color_jitter={train_augmentation['color_jitter']} on [{conditions}] "
            f"(validation unaugmented).",
            flush=True,
        )
    print(f"Train images: {len(train_dataset):,} | Validation images: {len(val_dataset):,}", flush=True)
    workers = settings["dataloader_workers"]
    if settings["cache"] in (True, "ram"):
        # A single process avoids duplicating the image cache across loader workers.
        workers = 0
        if train_augmentation:
            print("Skipping train image RAM cache because augmentation is enabled.")
            print(f"Caching {len(val_dataset):,} validation images in RAM (0 loader workers).")
            val_dataset.cache_images()
        else:
            print(f"Caching {len(train_dataset) + len(val_dataset):,} decoded images in RAM (0 loader workers).")
            train_dataset.cache_images()
            val_dataset.cache_images()

    loader_options = {
        "batch_size": settings["batch_size"],
        "num_workers": workers,
        "collate_fn": collate_rtdetr,
        "pin_memory": use_cuda,
    }
    generator = torch.Generator().manual_seed(settings["seed"])
    if fog_oversample > 1:
        from torch.utils.data import WeightedRandomSampler

        weights = fog_oversample_weights(train_dataset.image_paths, fog_oversample)
        fog_count = sum(
            weather_condition_from_filename(path) == "fog" for path in train_dataset.image_paths
        )
        expected_fog_share = (fog_oversample * fog_count) / (
            fog_oversample * fog_count + (len(train_dataset) - fog_count)
        )
        print(
            f"Fog oversample ×{fog_oversample:g}: {fog_count:,} fog images "
            f"(~{expected_fog_share:.1%} of each epoch's draws).",
            flush=True,
        )
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True,
            generator=generator,
        )
        train_loader = DataLoader(train_dataset, sampler=sampler, **loader_options)
    else:
        train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)
    metric = MeanAveragePrecision(box_format="xyxy")

    print(f"Loading RT-DETR weights from {settings['checkpoint']}…", flush=True)
    model = load_rtdetr_model(settings["checkpoint"], class_names).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    accumulation = settings["effective_batch_size"] // settings["batch_size"]
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=settings["warmup_steps"],
        num_training_steps=updates_per_epoch * settings["epochs"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and settings["amp"])

    print(f"Training device: {device}")
    print(f"Training images: {len(train_dataset):,} | Validation images: {len(val_dataset):,}")
    best_checkpoint = run_directory / "best_model"
    last_checkpoint = run_directory / "last_model"
    best_map, stale_epochs, history = -1.0, 0, []
    columns = ("epoch", "train_loss", "val_map50_95", "val_map50", "learning_rate", "epoch_seconds")
    with (run_directory / "training.csv").open("w", newline="", encoding="utf-8") as log:
        writer = csv.DictWriter(log, fieldnames=columns)
        writer.writeheader()
        for epoch in range(1, settings["epochs"] + 1):
            started_at = perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            print(f"\nRT-DETR | Epoch {epoch}/{settings['epochs']}")
            loss = train_loop(train_loader, model, optimizer, scheduler, scaler, device, settings)
            val_map, val_map50 = eval_loop(val_loader, model, processor, metric, device)
            if not math.isfinite(val_map) or val_map < 0:
                raise RuntimeError("Validation mAP is undefined. Check the exported validation labels.")

            if val_map > best_map:
                best_map, stale_epochs = val_map, 0
                model.save_pretrained(best_checkpoint)
                processor.save_pretrained(best_checkpoint)
            else:
                stale_epochs += 1

            # Always keep the latest epoch so an interrupted run can resume or be evaluated.
            model.save_pretrained(last_checkpoint)
            processor.save_pretrained(last_checkpoint)
            torch.save(
                {
                    "epoch": epoch,
                    "best_map": best_map,
                    "stale_epochs": stale_epochs,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                },
                last_checkpoint / "training_state.pt",
            )
            (run_directory / "last_checkpoint.json").write_text(
                json.dumps(
                    {
                        "epoch": epoch,
                        "best_map": best_map,
                        "val_map50_95": val_map,
                        "path": str(last_checkpoint.resolve()),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            row = {
                "epoch": epoch,
                "train_loss": loss,
                "val_map50_95": val_map,
                "val_map50": val_map50,
                "learning_rate": learning_rate,
                "epoch_seconds": perf_counter() - started_at,
            }
            history.append(row)
            writer.writerow(row)
            log.flush()
            print(f"  Loss: {loss:.4f} | Validation mAP50–95: {val_map:.2%} | Best: {best_map:.2%}")
            if settings["patience"] and stale_epochs >= settings["patience"]:
                print("Early stopping: validation mAP has stopped improving.")
                break

    if settings["plots"]:
        save_training_plot(history, run_directory / "training_curves.png")
    if not best_checkpoint.exists():
        raise FileNotFoundError(
            f"No best_model was saved under {best_checkpoint}. Check that validation mAP improved at least once."
        )
    return best_checkpoint.resolve()


# ---------------------------------------------------------------------------
# Dispatch and command line
# ---------------------------------------------------------------------------


def train_experiment(settings, dataset_yaml, run_directory):
    """Train one experiment selected by the command line."""
    dataset_yaml = Path(dataset_yaml).resolve()
    run_directory = Path(run_directory).resolve()
    model_type = settings["model"]
    validate_batch_settings(settings)

    if model_type in {"yolo", "ia_yolo"}:
        return train_yolo(settings, dataset_yaml, run_directory)
    if model_type == "rtdetr":
        return train_rtdetr(settings, dataset_yaml, run_directory)
    raise ValueError(f"Unknown model type: {model_type!r}")


def main(argv=None):
    """Train the selected experiments in command-line order."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="*", help="Experiment names from the config file.")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH,
        help="Experiment config (default: configs/primary.yaml).",
    )
    parser.add_argument("--all", action="store_true", help="Train every experiment in the config.")
    parser.add_argument("--epochs", type=int, help="Override the configured number of epochs (e.g. for a short test run).")
    parser.add_argument("--image-size", type=int, help="Override the configured image size (long side, pixels).")
    parser.add_argument(
        "--dataset-yaml", type=Path,
        help="Dataset YAML to use instead of data/ACDC_YOLO/ACDC.yaml.",
    )
    args = parser.parse_args(argv)
    for option in ("epochs", "image_size"):
        if getattr(args, option) is not None and getattr(args, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be a positive integer.")

    if args.all and args.experiments:
        parser.error("Use --all or specify experiment names.")

    config_path = (PROJECT_ROOT / args.config).resolve()
    try:
        shared, experiments = read_training_settings(config_path)
    except ValueError as error:
        parser.error(str(error))

    available = ", ".join(experiments)
    if not args.all and not args.experiments:
        parser.print_help()
        print(f"\nAvailable experiments in {config_path.name}: {available}")
        return

    selected_names = list(experiments) if args.all else args.experiments
    unknown_names = [name for name in selected_names if name not in experiments]
    if unknown_names:
        parser.error(f"Unknown experiment(s): {', '.join(unknown_names)}. Available: {available}")

    dataset_yaml = (PROJECT_ROOT / args.dataset_yaml).resolve() if args.dataset_yaml else YOLO_DATASET_PATH / "ACDC.yaml"
    if not dataset_yaml.is_file():
        parser.error(f"Dataset config not found at {dataset_yaml}. Run python -m src.data first.")

    cli_overrides = {}
    if args.epochs is not None:
        cli_overrides["epochs"] = args.epochs
    if args.image_size is not None:
        cli_overrides["image_size"] = args.image_size

    for experiment_name in selected_names:
        settings = shared.copy()
        settings.update(experiments[experiment_name])
        settings.update(cli_overrides)  # recorded in configuration.json with the run
        run_directory, created_at = create_run_directory(experiment_name)
        configuration = {
            "experiment": experiment_name,
            "created_at": created_at,
            "config_file": str(config_path),
            "dataset_yaml": str(dataset_yaml),
            "settings": settings,
        }
        save_run_configuration(run_directory, configuration)

        print_training_configuration(configuration, run_directory, shared, len(ACDC_CLASSES))

        checkpoint_path = train_experiment(
            settings=settings,
            dataset_yaml=dataset_yaml,
            run_directory=run_directory,
        )
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Selected checkpoint does not exist: {checkpoint_path}")
        configuration["best_checkpoint"] = str(checkpoint_path)
        last_checkpoint = run_directory / "last_model"
        if last_checkpoint.is_dir():
            configuration["last_checkpoint"] = str(last_checkpoint.resolve())
        save_run_configuration(run_directory, configuration)
        print(f"Best checkpoint: {checkpoint_path}")
        if last_checkpoint.is_dir():
            print(f"Last checkpoint:  {last_checkpoint.resolve()}")


if __name__ == "__main__":
    main()
