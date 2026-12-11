"""Train selected experiments on BDD100K and fine-tune on ACDC."""

from pathlib import Path
import sys

# Allow both direct script execution and python -m scripts.<command>.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.terminal_log import print_results, terminal_log

import argparse
from datetime import datetime
import json
import os
from src.utils import PROJECT_ROOT, load_config
from src.constants import ACDC_CLASSES, YOLO_DATASET_PATH_ACDC, YOLO_DATASET_PATH_BDD100K
from src.training.train import run_training

CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments.json"
RUNS_ROOT = PROJECT_ROOT / "runs"


def read_training_settings(config_path=CONFIG_PATH):
    """Load shared settings and the overrides for each named experiment."""
    config = load_config(config_path)
    shared = config.get("shared")
    experiments = config.get("experiments")

    if not isinstance(shared, dict):
        raise ValueError(f"{config_path} must contain a shared settings object.")
    if not isinstance(experiments, dict) or not experiments:
        raise ValueError(f"{config_path} must define at least one experiment.")

    for name, overrides in experiments.items():
        if not name or name in {".", ".."} or Path(name).name != name:
            raise ValueError(f"Invalid experiment name: {name!r}. Use a single folder name.")
        if not isinstance(overrides, dict):
            raise ValueError(f"Settings for {name!r} must be a JSON object.")

    return shared, experiments


def create_run_directory(experiment_name):
    """Create a new timestamped folder under the selected experiment."""
    current_time = datetime.now().astimezone()
    timestamp = current_time.strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_directory = RUNS_ROOT / experiment_name / timestamp
    run_directory.mkdir(parents=True)
    return run_directory, current_time.isoformat()


def save_run_configuration(run_directory, configuration):
    """Save configuration paths relative to the project root."""
    stored_configuration = configuration.copy()
    for key in ("dataset_yaml", "best_checkpoint"):
        if key in stored_configuration:
            path = Path(stored_configuration[key])
            if path.is_absolute():
                stored_configuration[key] = os.path.relpath(path, PROJECT_ROOT)

    settings = stored_configuration.get("settings")
    if isinstance(settings, dict) and "checkpoint" in settings:
        settings = settings.copy()
        checkpoint = Path(settings["checkpoint"])
        if checkpoint.is_absolute():
            settings["checkpoint"] = os.path.relpath(checkpoint, PROJECT_ROOT)
        stored_configuration["settings"] = settings

    configuration_path = run_directory / "configuration.json"
    with configuration_path.open("w", encoding="utf-8") as file:
        json.dump(stored_configuration, file, indent=2)
        file.write("\n")


def print_training_configuration(configuration, run_directory, class_count):
    """Print the dataset, model, and training settings before launching a run."""
    settings = configuration["settings"]
    dataset_yaml = Path(configuration["dataset_yaml"])
    data_directory = dataset_yaml.parent
    image_counts = {}
    for split in ("train", "val", "test"):
        images = data_directory / "images" / split
        if images.is_dir():
            count = sum(
                path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
                for path in images.iterdir()
            )
            image_counts[split] = f"{count:,}"
        else:
            image_counts[split] = "Unavailable"

    if configuration["dataset"] == "ACDC":
        split_details = "  Split source:                  ACDC train grouped by recording, official val as test\n"
    else:
        split_details = "  Split source:                  Official BDD100K train and validation\n"
    augmentation = "Enabled" if settings.get("augmentation") else "Disabled"
    print(
        "\n========== Training Configuration ==========\n"
        f"Run directory: {run_directory}\n"
        "\nDataset parameters\n"
        f"  Dataset:                       {configuration['dataset']}\n"
        f"  Data directory:                {data_directory}\n"
        f"  Dataset YAML:                  {dataset_yaml}\n"
        f"  Exported training images:      {image_counts['train']}\n"
        f"  Exported validation images:    {image_counts['val']}\n"
        f"  Exported test images:          {image_counts['test']}\n"
        f"{split_details}"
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
        f"  Warmup epochs:                 {settings.get('warmup_epochs', 3.0)}\n"
        f"  Warmup bias learning rate:     {settings.get('warmup_bias_lr', 0.0)}\n"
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


def train(run_directory, configuration, resume_from=None):
    """Train on one dataset and record the best validation checkpoint."""
    root = run_directory.parent if configuration["dataset"] == "BDD100K" else run_directory
    with terminal_log(root / "training.txt"):
        checkpoint = train_stage(run_directory, configuration, resume_from)
        metrics = "training.csv" if configuration["settings"]["model"] in {"rtdetr", "yolos"} else "results.csv"
        if (run_directory / metrics).is_file():
            print_results(run_directory / metrics)
        return checkpoint


def train_stage(run_directory, configuration, resume_from):
    if resume_from is None:
        save_run_configuration(run_directory, configuration)
    print_training_configuration(configuration, run_directory, len(ACDC_CLASSES))

    checkpoint = run_training(
        settings=configuration["settings"],
        dataset_yaml=Path(configuration["dataset_yaml"]),
        run_directory=run_directory,
        resume_from=resume_from,
    )
    checkpoint_path = (run_directory / checkpoint).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Selected checkpoint does not exist: {checkpoint_path}")

    configuration["best_checkpoint"] = str(checkpoint_path)
    save_run_configuration(run_directory, configuration)
    print(f"Best checkpoint: {checkpoint_path}")
    return checkpoint_path


def configure_acdc(settings):
    settings["image_size"] = settings["ACDC_image_size"]
    settings["batch_size"] = settings["ACDC_batch_size"]
    settings["epochs"] = settings["ACDC_epochs"]
    settings["patience"] = settings["ACDC_patience"]
    settings["learning_rate"] = settings.get("ACDC_learning_rate", 0.0001)
    settings["cache"] = settings.get("ACDC_cache", False)


def resume_stage(path):
    checkpoint = (PROJECT_ROOT / Path(path.replace("\\", "/"))).resolve()
    stage = checkpoint.parent.parent
    if checkpoint.name != "last.pt" or checkpoint.parent.name != "weights" or not checkpoint.is_file():
        raise ValueError(f"Expected an existing weights/last.pt from the interrupted stage: {checkpoint}")
    with (stage / "configuration.json").open(encoding="utf-8") as file:
        config = json.load(file)
    settings = config["settings"]
    if settings["model"] not in {"yolo", "ia_yolo"}:
        raise ValueError("Only YOLO and IA-YOLO checkpoints support resume.")
    if config.get("best_checkpoint"):
        raise ValueError(f"{stage} is already marked complete.")
    bdd_stage = config["dataset"] == "BDD100K"
    if bdd_stage and (stage.parent / "configuration.json").exists():
        raise ValueError("The ACDC stage already exists. Resume its weights/last.pt instead.")
    config["dataset_yaml"] = str(PROJECT_ROOT / config["dataset_yaml"].replace("\\", "/"))
    best = train(stage, config, resume_from=checkpoint)
    if bdd_stage:
        settings = settings.copy()
        configure_acdc(settings)
        settings["checkpoint"] = str(best)
        acdc_config = dict(config, dataset="ACDC", dataset_yaml=str(YOLO_DATASET_PATH_ACDC / "ACDC.yaml"),
                           settings=settings)
        del acdc_config["best_checkpoint"]
        train(stage.parent, acdc_config)


def main(argv=None):
    """Train the selected experiments in command-line order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*", help="Optional interrupted weights/last.pt first, followed by fresh experiment names.")
    parser.add_argument("--all", action="store_true", help="Train every configured experiment.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Experiment configuration file")
    args = parser.parse_args(argv)

    if args.all and args.experiments:
        parser.error("Use --all or specify experiment names.")

    try:
        shared, experiments = read_training_settings(args.config)
    except ValueError as error:
        parser.error(str(error))

    available = ", ".join(experiments)
    if not args.all and not args.experiments:
        parser.print_help()
        print(f"\nAvailable experiments: {available}")
        return

    resume_path = args.experiments.pop(0) if args.experiments and args.experiments[0].lower().endswith(".pt") else None
    selected_names = list(experiments) if args.all else args.experiments
    unknown_names = [name for name in selected_names if name not in experiments]
    if unknown_names:
        parser.error(f"Unknown experiment(s): {', '.join(unknown_names)}. Available: {available}")

    acdc_dataset_yaml = YOLO_DATASET_PATH_ACDC / "ACDC.yaml"
    bdd_dataset_yaml = YOLO_DATASET_PATH_BDD100K / "BDD100K.yaml"
    selected_settings = []
    for experiment_name in selected_names:
        settings = shared.copy()
        settings.update(experiments[experiment_name])
        if settings["model"] in {"yolo", "ia_yolo"}:
            settings["checkpoint"] = str(PROJECT_ROOT / settings["checkpoint"])
        if not isinstance(settings.setdefault("ACDC_dataset_only", False), bool):
            parser.error(f"ACDC_dataset_only must be true or false for {experiment_name}.")
        if not isinstance(settings.get("use_onerestore", False), bool):
            parser.error(f"use_onerestore must be true or false for {experiment_name}.")
        for key in ("preview_every", "onerestore_preview_every"):
            interval = settings.get(key, 0)
            if type(interval) is not int or interval < 0:
                parser.error(f"{key} must be a nonnegative integer for {experiment_name}.")
        selected_settings.append((experiment_name, settings))

    required_datasets = [acdc_dataset_yaml] if selected_settings else []
    if any(not settings["ACDC_dataset_only"] for _, settings in selected_settings):
        required_datasets.append(bdd_dataset_yaml)
    for dataset_yaml in required_datasets:
        if not dataset_yaml.is_file():
            parser.error(f"Dataset config not found at {dataset_yaml}. Run python -m scripts.preprocess first.")

    if resume_path:
        try:
            resume_stage(resume_path)
        except (OSError, ValueError) as error:
            parser.error(str(error))

    for experiment_name, settings in selected_settings:
        configure_acdc(settings)
        run_directory, created_at = create_run_directory(experiment_name)
        acdc_configuration = {
            "experiment": experiment_name,
            "created_at": created_at,
            "dataset": "ACDC",
            "dataset_yaml": str(acdc_dataset_yaml),
            "settings": settings,
        }

        if not settings["ACDC_dataset_only"]:
            bdd_settings = settings.copy()
            bdd_settings["image_size"] = bdd_settings["BDD100K_image_size"]
            bdd_settings["batch_size"] = bdd_settings["BDD100K_batch_size"]
            bdd_settings["epochs"] = bdd_settings["BDD100K_epochs"]
            bdd_settings["patience"] = bdd_settings["BDD100K_patience"]
            bdd_settings["learning_rate"] = bdd_settings.get("BDD100K_learning_rate", 0.0001)
            bdd_settings["cache"] = settings.get("BDD100K_cache", False)
            bdd_configuration = acdc_configuration.copy()
            bdd_configuration.update({
                "dataset": "BDD100K",
                "dataset_yaml": str(bdd_dataset_yaml),
                "settings": bdd_settings,
            })
            bdd_run_directory = run_directory / "bdd100k_pretraining"
            bdd_run_directory.mkdir()
            bdd_checkpoint = train(bdd_run_directory, bdd_configuration)
            settings["checkpoint"] = str(bdd_checkpoint)

        train(run_directory, acdc_configuration)


if __name__ == "__main__":
    main()
