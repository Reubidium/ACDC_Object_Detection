"""Atomic, epoch-boundary training checkpoints, including random state."""

import os
from pathlib import Path
import random

import numpy as np
import torch

FORMAT_VERSION = 1


def capture_rng(generator):
    numpy_state = np.random.get_state()
    state = {
        'python': random.getstate(),
        'numpy': [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        'torch': torch.get_rng_state(),
        'loader': generator.get_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state['mps'] = torch.mps.get_rng_state()
    return state


def restore_rng(state, generator):
    random.setstate(state['python'])
    algorithm, values, position, has_gauss, cached_gauss = state['numpy']
    np.random.set_state((algorithm, np.asarray(values, dtype=np.uint32),
                         position, has_gauss, cached_gauss))
    torch.set_rng_state(state['torch'])
    generator.set_state(state['loader'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
    if 'mps' in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state['mps'])


def save_training_state(path, *, model, optimizer, scheduler, scaler, generator,
                        epoch, best_map, stale, history, config, dirs,
                        smoke_test, stopped_early, model_config, processor_config):
    """Save after scheduler.step(); the next update belongs to epoch + 1.

    Keep the previous complete state until the new file has been flushed and
    atomically replaced. Inference exports are independent of this snapshot.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(
        format_version=FORMAT_VERSION, model=model.state_dict(),
        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
        scaler=scaler.state_dict(), rng=capture_rng(generator),
        epoch=epoch, best_map=best_map, stale=stale, history=history,
        config=config, dirs={key: str(value) for key, value in dirs.items()},
        smoke_test=smoke_test, stopped_early=stopped_early,
        model_config=model_config, processor_config=processor_config,
    )
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_training_state(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path /= 'training_state.pt'
    if not path.is_file():
        raise FileNotFoundError(
            f'No resumable state at {path}. Older model-only checkpoints cannot resume training.'
        )
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format_version') != FORMAT_VERSION:
        raise ValueError('Unsupported training checkpoint format.')
    required = {'model', 'optimizer', 'scheduler', 'scaler', 'rng', 'epoch',
                'best_map', 'stale', 'history', 'config', 'dirs', 'smoke_test',
                'stopped_early', 'model_config', 'processor_config'}
    if not required.issubset(state):
        raise ValueError('Incomplete training checkpoint.')
    return state


def restore_training_state(state, model, optimizer, scheduler, scaler, generator):
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    if state['scaler'] and scaler.is_enabled():
        scaler.load_state_dict(state['scaler'])
    # Restore RNG last: initialization and loading must not advance resumed RNG.
    restore_rng(state['rng'], generator)
