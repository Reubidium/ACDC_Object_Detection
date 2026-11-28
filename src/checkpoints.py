"""Completed epoch snapshots for mounted Azure outputs and portable restore."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from uuid import uuid4


def publish_epoch_snapshot(run_directory, output_root, epoch):
    run_directory, output_root = Path(run_directory).resolve(), Path(output_root).resolve()
    if run_directory == output_root or run_directory in output_root.parents or output_root in run_directory.parents:
        raise ValueError('Durable output and local run directories must not overlap.')
    destination = output_root / run_directory.parent.name / run_directory.name / 'epochs' / f'epoch_{epoch:04d}_{uuid4().hex[:8]}'
    shutil.copytree(run_directory, destination, ignore=shutil.ignore_patterns('COMPLETE.json'))
    required = ['configuration.json', 'training.csv', 'best_model/model.safetensors',
                'last_model/model.safetensors', 'last_model/training_state.pt']
    if any(not (destination / name).is_file() for name in required):
        raise ValueError('Incomplete checkpoint: no completion marker will be published.')
    files = {p.relative_to(destination).as_posix(): p.stat().st_size
             for p in destination.rglob('*') if p.is_file() and p.name != 'COMPLETE.json'}
    marker = {'epoch': epoch, 'completed_at': datetime.now(timezone.utc).isoformat(), 'files': files}
    # Written last: interrupted copies have no valid marker and are ignored on restore.
    (destination / 'COMPLETE.json').write_text(json.dumps(marker, indent=2), encoding='utf-8')
    print(f'Persistent checkpoint copy complete: epoch {epoch} -> {destination}', flush=True)
    return destination


def latest_epoch_snapshot(run_output):
    candidates = []
    for marker_path in Path(run_output).glob('epochs/*/COMPLETE.json'):
        try:
            marker = json.loads(marker_path.read_text(encoding='utf-8'))
            folder = marker_path.parent
            files = marker['files']
            required = {'configuration.json', 'training.csv', 'best_model/model.safetensors',
                        'last_model/model.safetensors', 'last_model/training_state.pt'}
            if not required <= files.keys():
                continue
            for name, size in files.items():
                path = (folder / name).resolve()
                if not path.is_relative_to(folder.resolve()) or not path.is_file() or path.stat().st_size != size:
                    break
            else:
                candidates.append((int(marker['epoch']), marker['completed_at'], folder))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return max(candidates)[2] if candidates else None
