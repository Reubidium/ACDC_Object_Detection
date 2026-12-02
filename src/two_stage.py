"""Train on official BDD, then fine-tune on the ACDC recording split.

``--acdc-only`` skips BDD and starts from the COCO checkpoint.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path, PureWindowsPath
import shutil

from .data import (ACDC_RECORDING_SPLIT, BDD_LABELED_TRAIN_MIN, BDD_OFFICIAL_TRAIN_MAX,
                   BDD_OFFICIAL_VAL, CLASSES, read_rtdetr_dataset_config)
from .train import (create_run_directory, print_training_configuration, read_training_settings,
                    resume_run, save_run_configuration, train_experiment)
from .train import mirror_run
from .utils import PROJECT_ROOT


def bdd_checkpoint(run):
    run = Path(run).resolve()
    configuration = json.loads((run / "configuration.json").read_text(encoding="utf-8"))
    if configuration.get("experiment") != "bdd_pretrain":
        raise ValueError("Expected a bdd_pretrain run, not a mixed ACDC/BDD run.")
    checkpoint = run / "best_model"
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"No completed BDD checkpoint at {checkpoint}")
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    names = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]
    if names != CLASSES:
        raise ValueError("BDD checkpoint class order must match ACDC's eight classes.")
    return checkpoint


def save_progress(path, progress, output_root=None):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    temporary.replace(path)
    if output_root is not None:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        published = output_root / 'pipeline.json'
        temporary = output_root / 'pipeline.tmp'
        temporary.write_text(json.dumps(progress, indent=2), encoding='utf-8')
        temporary.replace(published)


def run_stage(name, settings, dataset_yaml, progress, progress_path, output_root=None):
    _, _, names = read_rtdetr_dataset_config(dataset_yaml)
    if names != CLASSES:
        raise ValueError("Both stages must use the same eight classes in the same order.")
    saved = progress["stages"].get(name)
    if saved:
        run = Path(saved["run"])
        if saved["status"] != "complete":
            config = json.loads((run / "configuration.json").read_text(encoding="utf-8"))
            state_file = run / "last_model" / "training_state.pt"
            if state_file.is_file():
                from .train import load_training_state
                state = load_training_state(state_file, "cpu")
                limit = config["settings"]["epochs"]
                patience = config["settings"]["patience"]
                finished = state["epoch"] >= limit or (patience and state["stale_epochs"] >= patience)
                del state
                if not finished:
                    resume_run(run, output_root=output_root)
            else:
                best = train_experiment(config["settings"], config["dataset_yaml"], run,
                                        **({'output_root': output_root} if output_root is not None else {}))
                config["best_checkpoint"] = str(best)
                save_run_configuration(run, config)
    else:
        run, created = create_run_directory(name)
        configuration = {"experiment": name, "created_at": created,
                         "config_file": progress["config_file"], "dataset_yaml": str(dataset_yaml),
                         "settings": settings, "pipeline": str(progress_path)}
        if name == "acdc_finetune":
            configuration["initialized_from_bdd_checkpoint"] = settings["checkpoint"]
        save_run_configuration(run, configuration)
        progress["stages"][name] = {"run": str(run), "run_name": run.name, "status": "running"}
        save_progress(progress_path, progress, output_root)
        print_training_configuration(configuration, run, settings, len(names))
        best = train_experiment(settings, dataset_yaml, run,
                                **({'output_root': output_root} if output_root is not None else {}))
        configuration["best_checkpoint"] = str(best)
        configuration["last_checkpoint"] = str(run / "last_model")
        save_run_configuration(run, configuration)
    if not (run / "best_model" / "model.safetensors").is_file():
        raise FileNotFoundError(f"No best checkpoint was produced in {run}")
    if output_root is not None and settings.get('versioned_outputs', False):
        from .checkpoints import latest_epoch_snapshot, publish_epoch_snapshot
        # A completed stage restored into a new job needs a durable snapshot in
        # that job's output too, so a second interruption remains recoverable.
        if latest_epoch_snapshot(Path(output_root) / name / run.name) is None:
            from .train import load_training_state
            state = load_training_state(run / 'last_model' / 'training_state.pt', 'cpu')
            epoch = state['epoch']
            del state
            publish_epoch_snapshot(run, output_root, epoch)
    progress["stages"][name]["status"] = "complete"
    mirror_run(run, output_root)
    save_progress(progress_path, progress, output_root)
    return run


def expected_image_counts(source, info):
    """Official BDD labeled split, or the ACDC recording split."""
    images = info['images']
    if source == 'BDD':
        train_count = images.get('train', 0)
        if (info.get('selection') != 'official' or images.get('val') != BDD_OFFICIAL_VAL
                or not BDD_LABELED_TRAIN_MIN <= train_count <= BDD_OFFICIAL_TRAIN_MAX
                or set(images) != {'train', 'val'}):
            raise ValueError(
                'BDD export must be the official labeled split '
                '(about 69,863 train / 10,000 val), not a subset: '
                f'{images}'
            )
        return {'train': train_count, 'val': BDD_OFFICIAL_VAL}
    if images != ACDC_RECORDING_SPLIT or info.get('split') != 'recording':
        raise ValueError(
            'ACDC export must be the recording split, 1,246 train / 354 val / 406 test: '
            f'{images}'
        )
    return dict(ACDC_RECORDING_SPLIT)


def validate_datasets(data_dir, settings, sources=('BDD', 'ACDC')):  # noqa: ARG001
    """Check uploaded manifests and actual file counts without loading a GPU model."""
    fingerprints = {}
    for source in sources:
        root = Path(data_dir) / source
        info = json.loads((root / 'export_info.json').read_text(encoding='utf-8'))
        expected = expected_image_counts(source, info)
        if info['images'] != expected:
            raise ValueError(f'{source} export does not match the configured image counts: {info["images"]}')
        _, _, names = read_rtdetr_dataset_config(root / 'ACDC.yaml')
        if names != CLASSES:
            raise ValueError(f'{source} class order differs from the model.')
        for split, count in expected.items():
            images = {p.stem for p in (root / 'images' / split).iterdir()
                      if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'}}
            labels = {p.stem for p in (root / 'labels' / split).glob('*.txt')}
            if len(images) != count or images != labels:
                raise ValueError(f'{source} {split}: image/label files do not match the manifest.')
        fingerprints[source] = info.get('selection_sha256', {'images': expected, 'seed': info.get('seed')})
        print(f'Validated {source}: {expected}', flush=True)
    return fingerprints


def restore_pipeline(output_root, data_dir):
    """Restore finished epoch snapshots into new local run directories on any OS."""
    from .checkpoints import latest_epoch_snapshot
    output_root, data_dir = Path(output_root).resolve(), Path(data_dir).resolve()
    progress = json.loads((output_root / 'pipeline.json').read_text(encoding='utf-8'))
    progress['data_dir'] = str(data_dir)
    if progress.get('data_fingerprint') != validate_datasets(data_dir, progress['settings']):
        raise ValueError('Restore requires the exact original dataset selection.')
    for name in ('bdd_pretrain', 'acdc_finetune'):
        if name not in progress['stages']:
            continue
        saved = progress['stages'][name]
        old_name = saved.get('run_name') or PureWindowsPath(saved['run']).name
        snapshot = latest_epoch_snapshot(output_root / name / old_name)
        if snapshot is None and saved['status'] == 'complete':
            raise FileNotFoundError(f'No completed durable snapshot for {name}.')
        run, created = create_run_directory(name)
        if snapshot is not None:
            shutil.copytree(snapshot, run, dirs_exist_ok=True, ignore=shutil.ignore_patterns('COMPLETE.json'))
            configuration = json.loads((run / 'configuration.json').read_text(encoding='utf-8'))
        else:
            configuration = {'experiment': name, 'created_at': created, 'settings': dict(progress['settings'][name])}
        configuration['dataset_yaml'] = str(data_dir / ('BDD' if name == 'bdd_pretrain' else 'ACDC') / 'ACDC.yaml')
        configuration['best_checkpoint'] = str(run / 'best_model')
        configuration['last_checkpoint'] = str(run / 'last_model')
        if name == 'acdc_finetune':
            configuration['settings']['checkpoint'] = str(Path(progress['stages']['bdd_pretrain']['run']) / 'best_model')
        configuration['restored_from'] = str(snapshot) if snapshot else 'No epoch completed; restarting stage.'
        save_run_configuration(run, configuration)
        saved['run'], saved['run_name'] = str(run), run.name
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "rtdetr_two_stage.yaml")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "RTDETR_BDD_ACDC")
    parser.add_argument("--output-dir", type=Path, help="Publish completed epoch snapshots and pipeline state here.")
    parser.add_argument("--restore-from", type=Path, help="A downloaded/mounted Azure runs output containing pipeline.json.")
    parser.add_argument("--validate-only", action='store_true', help="Check data and config without starting training.")
    parser.add_argument("--bdd-run", type=Path, help="Skip BDD training and adapt this completed BDD run.")
    parser.add_argument("--acdc-only", action="store_true",
                        help="Train on ACDC from the COCO checkpoint and skip BDD pretraining.")
    parser.add_argument("--resume", type=Path, help="Resume a pipeline.json after an interrupted stage.")
    args = parser.parse_args()
    if args.acdc_only and any(value is not None for value in (args.resume, args.restore_from, args.bdd_run)):
        parser.error('--acdc-only starts a new run from the COCO checkpoint.')
    if sum(value is not None for value in (args.resume, args.restore_from, args.bdd_run)) > 1:
        parser.error('Use only one of --resume, --restore-from, --bdd-run.')
    if args.validate_only:
        shared, experiments = read_training_settings(args.config)
        sources = ('ACDC',) if args.acdc_only else ('BDD', 'ACDC')
        validate_datasets(args.data_dir, {name: dict(shared, **v) for name, v in experiments.items()}, sources)
        return
    if args.restore_from:
        progress = restore_pipeline(args.restore_from, args.data_dir)
        folder = PROJECT_ROOT / 'runs' / 'bdd_to_acdc' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        folder.mkdir(parents=True)
        progress_path = folder / 'pipeline.json'
        save_progress(progress_path, progress, args.output_dir)
    elif args.resume:
        if args.bdd_run:
            parser.error("Use --resume or --bdd-run.")
        progress_path = args.resume.resolve()
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
    else:
        data_dir = args.data_dir.resolve()
        required = ("ACDC",) if args.acdc_only else ("BDD", "ACDC")
        for name in required:
            if not (data_dir / name / "ACDC.yaml").is_file():
                parser.error("Prepare the datasets first: python -m src.prepare_two_stage")
        shared, experiments = read_training_settings(args.config)
        folder = PROJECT_ROOT / "runs" / "bdd_to_acdc" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        progress_path = folder / "pipeline.json"
        progress = {"config_file": str(args.config.resolve()), "data_dir": str(data_dir),
                    "acdc_only": args.acdc_only,
                    "settings": {name: dict(shared, **overrides) for name, overrides in experiments.items()},
                    "stages": {}}
        if args.acdc_only:
            progress["stages"]["bdd_pretrain"] = {"status": "skipped"}
        elif args.bdd_run:
            bdd_checkpoint(args.bdd_run)
            progress["stages"]["bdd_pretrain"] = {"run": str(args.bdd_run.resolve()), "status": "complete"}
        progress['data_fingerprint'] = validate_datasets(data_dir, progress['settings'], required)
        save_progress(progress_path, progress, args.output_dir)
    print(f"Pipeline state: {progress_path}", flush=True)
    data_dir = Path(progress["data_dir"])
    if progress.get("acdc_only"):
        coco = progress["settings"]["bdd_pretrain"]["checkpoint"]
        if not coco or coco == "BDD_STAGE_CHECKPOINT_REQUIRED":
            raise ValueError("ACDC-only training needs the COCO checkpoint in bdd_pretrain.checkpoint.")
        fine_settings = dict(progress["settings"]["acdc_finetune"], checkpoint=coco)
        run_stage("acdc_finetune", fine_settings, data_dir / "ACDC" / "ACDC.yaml",
                  progress, progress_path, args.output_dir)
        print("ACDC-only training completed.", flush=True)
        return
    bdd_run = run_stage("bdd_pretrain", progress["settings"]["bdd_pretrain"], data_dir / "BDD" / "ACDC.yaml",
                        progress, progress_path, args.output_dir)
    fine_settings = dict(progress["settings"]["acdc_finetune"], checkpoint=str(bdd_checkpoint(bdd_run)))
    run_stage("acdc_finetune", fine_settings, data_dir / "ACDC" / "ACDC.yaml", progress, progress_path, args.output_dir)
    print("BDD training and ACDC fine-tuning completed.", flush=True)


if __name__ == "__main__":
    main()
