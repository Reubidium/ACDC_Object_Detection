"""Evaluate saved best checkpoints before a training run has finalized its config."""

import json

import pytest

from src.evaluate import load_run_configuration


def test_in_progress_rtdetr_uses_saved_best_without_modifying_training_config(tmp_path):
    dataset = tmp_path / 'ACDC.yaml'
    dataset.write_text('names: []')
    configuration = {'settings': {'model': 'rtdetr'}, 'dataset_yaml': str(dataset)}
    path = tmp_path / 'configuration.json'
    path.write_text(json.dumps(configuration))
    best = tmp_path / 'best_model'
    best.mkdir()
    (best / 'config.json').write_text('{}')
    (best / 'model.safetensors').write_bytes(b'checkpoint')
    loaded, checkpoint, selected_dataset = load_run_configuration(tmp_path)
    assert checkpoint == best
    assert selected_dataset == dataset
    assert loaded['best_checkpoint'] == str(best)
    assert json.loads(path.read_text()) == configuration


def test_missing_best_weights_are_not_replaced_with_last_checkpoint(tmp_path):
    (tmp_path / 'configuration.json').write_text(json.dumps({'settings': {'model': 'rtdetr'}}))
    last = tmp_path / 'last_model'
    last.mkdir()
    (last / 'model.safetensors').write_bytes(b'last checkpoint')
    with pytest.raises(ValueError, match='No best checkpoint'):
        load_run_configuration(tmp_path)


def test_explicit_checkpoint_paths_keep_their_existing_behavior(tmp_path):
    dataset = tmp_path / 'ACDC.yaml'
    dataset.write_text('names: []')
    best = tmp_path / 'best_model'
    best.mkdir()
    configuration = {'settings': {'model': 'rtdetr'}, 'dataset_yaml': str(dataset),
                     'best_checkpoint': str(best)}
    (tmp_path / 'configuration.json').write_text(json.dumps(configuration))
    assert load_run_configuration(tmp_path)[1] == best
