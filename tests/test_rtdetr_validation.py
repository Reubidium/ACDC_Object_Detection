"""Source isolation, checkpoint metrics, and GPU benchmark selection."""

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.benchmark_rtdetr import choose_batch
from src.data import split_validation_sources
from src.train import validate_rtdetr_epoch


def test_validation_partition_keeps_original_paths_and_labels():
    paths = [Path('fog_001.png'), Path('night_bdd_002.png'), Path('rain_003.png')]
    dataset = SimpleNamespace(image_paths=paths, _cached_images=['old'], label_directory='labels/val')
    parts = split_validation_sources(dataset)
    assert parts['acdc'].image_paths == [paths[0], paths[2]]
    assert parts['bdd'].image_paths == [paths[1]]
    assert dataset.image_paths == paths and dataset._cached_images == ['old']
    assert parts['acdc'].label_directory == 'labels/val'
    assert parts['acdc']._cached_images is None


def test_acdc_validation_rejects_bdd_only():
    with pytest.raises(ValueError, match='requires ACDC'):
        split_validation_sources(SimpleNamespace(image_paths=[Path('fog_bdd_001.png')]))


def test_bdd_runs_every_five_epochs_without_controlling_checkpoint_score(monkeypatch, tmp_path):
    calls = []

    def evaluate(loader, *args):
        calls.append(loader)
        return (0.24, 0.40) if loader == 'acdc' else (0.8, 0.9)

    monkeypatch.setattr('src.metrics.eval_loop', evaluate)
    for epoch in (1, 5, 6, 10):
        assert validate_rtdetr_epoch(epoch, 'acdc', 'bdd', 5, None, None, None, 'cpu', tmp_path) == (0.24, 0.40)
    assert calls == ['acdc', 'acdc', 'bdd', 'acdc', 'acdc', 'bdd']
    with (tmp_path / 'bdd_validation.csv').open(newline='') as log:
        rows = list(csv.DictReader(log))
    assert [row['epoch'] for row in rows] == ['5', '10']
    assert float(rows[0]['val_map50_95']) == 0.8


def test_empty_bdd_is_supported_and_invalid_primary_scores_fail(monkeypatch, tmp_path):
    monkeypatch.setattr('src.metrics.eval_loop', lambda *args: (0.3, 0.5))
    assert validate_rtdetr_epoch(5, 'acdc', None, 5, None, None, None, 'cpu', tmp_path) == (0.3, 0.5)
    assert not (tmp_path / 'bdd_validation.csv').exists()
    monkeypatch.setattr('src.metrics.eval_loop', lambda *args: (float('nan'), 0.5))
    with pytest.raises(RuntimeError, match='undefined'):
        validate_rtdetr_epoch(5, 'acdc', None, 5, None, None, None, 'cpu', tmp_path)


def test_benchmark_selects_throughput_and_ignores_failed_candidates():
    fast = {'batch_size': 4, 'status': 'ok', 'images_per_second': 20}
    slow = {'batch_size': 8, 'status': 'ok', 'images_per_second': 18}
    assert choose_batch([fast, slow]) == 4
    assert choose_batch([{'batch_size': 4, 'status': 'failed'}, slow]) == 8
    with pytest.raises(RuntimeError, match='Neither'):
        choose_batch([{'batch_size': 4, 'status': 'failed'}])
