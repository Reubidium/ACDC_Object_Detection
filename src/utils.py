"""Configuration, reproducibility, and device helpers for experiments."""

import json
from pathlib import Path
import random

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with Path(path).open() as handle:
        config = yaml.safe_load(handle)
    if config['model']['num_labels'] != 8:
        raise ValueError('ACDC requires eight detection classes.')
    if config['model']['crowd_policy'] not in (
            'exclude_from_matching_keep_for_evaluation', 'ignore_unmatched_same_class_crowd'):
        raise ValueError('Unsupported crowd policy.')
    if config['model']['crowd_policy'] == 'ignore_unmatched_same_class_crowd':
        if not 0 < config['model'].get('crowd_ioa_threshold', 0) <= 1:
            raise ValueError('crowd_ioa_threshold must be in (0, 1].')
    if config['data']['train_split'] != 'train' or config['data']['val_split'] != 'val':
        raise ValueError('This experiment uses the official train and val splits.')
    for name in ('epochs', 'batch_size', 'accumulation_steps', 'patience'):
        if config['training'][name] < 1:
            raise ValueError(f'{name} must be positive.')
    if config['model']['image_size'] < 128 or config['model']['image_size'] % 32:
        raise ValueError('image_size must be a multiple of 32 and at least 128.')
    for section, names in [('data', ('root', 'image_root')),
                           ('outputs', ('logs', 'checkpoints', 'figures'))]:
        for name in names:
            path = Path(config[section][name]).expanduser()
            config[section][name] = str(path if path.is_absolute() else PROJECT_ROOT / path)
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(name):
    if name == 'auto':
        # CUDA is the recommended training backend; CPU is a portable fallback.
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but no CUDA device is available.')
    if name == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS requested but unavailable.')
    return torch.device(name)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
