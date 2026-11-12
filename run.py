"""Launch selected ACDC experiments and save their run configurations."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from utils import load_config
from constants import ACDC_CLASSES, YOLO_DATASET_PATH_ACDC
from train import train_experiment


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments.json"
RUNS_ROOT = PROJECT_ROOT / "runs"


def read_training_settings():
    """Load shared settings and the overrides for each named experiment."""
    config = load_config(CONFIG_PATH)
    shared = config.get("shared")
    experiments = config.get("experiments")

    if not isinstance(shared, dict):
        raise ValueError(f"{CONFIG_PATH} must contain a shared settings object.")
    if not isinstance(experiments, dict) or not experiments:
        raise ValueError(f"{CONFIG_PATH} must define at least one experiment.")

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

    train_split = shared.get("train_split", 0.9)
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


def main(argv=None):
    """Train the selected experiments in command-line order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*", help="Names from configs/experiments.json.")
    parser.add_argument("--all", action="store_true", help="Train every configured experiment.")
    args = parser.parse_args(argv)

    if args.all and args.experiments:
        parser.error("Use --all or specify experiment names.")

    try:
        shared, experiments = read_training_settings()
    except ValueError as error:
        parser.error(str(error))

    available = ", ".join(experiments)
    if not args.all and not args.experiments:
        parser.print_help()
        print(f"\nAvailable experiments: {available}")
        return

    selected_names = list(experiments) if args.all else args.experiments
    unknown_names = [name for name in selected_names if name not in experiments]
    if unknown_names:
        parser.error(f"Unknown experiment(s): {', '.join(unknown_names)}. Available: {available}") 

    dataset_yaml = PROJECT_ROOT / YOLO_DATASET_PATH_ACDC / "ACDC.yaml"
    if not dataset_yaml.is_file():
        parser.error(f"Dataset config not found at {dataset_yaml}. Run preprocess.py first.")

    for experiment_name in selected_names:
        settings = shared.copy()
        settings.update(experiments[experiment_name])
        run_directory, created_at = create_run_directory(experiment_name)
        configuration = {
            "experiment": experiment_name,
            "created_at": created_at,
            "dataset_yaml": str(dataset_yaml),
            "settings": settings,
        }
        save_run_configuration(run_directory, configuration)

        print_training_configuration(configuration, run_directory, shared, len(ACDC_CLASSES))

        checkpoint = train_experiment(
            settings=settings,
            dataset_yaml=dataset_yaml,
            run_directory=run_directory,
        )
        checkpoint_path = (run_directory / checkpoint).resolve()
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Selected checkpoint does not exist: {checkpoint_path}")
        configuration["best_checkpoint"] = str(checkpoint_path)
        save_run_configuration(run_directory, configuration)
        print(f"Best checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
