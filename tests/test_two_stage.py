"""Dataset isolation and BDD-to-ACDC weight transfer."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from src.data import BDD100KDetection, CLASSES, RTDetrDataset, read_rtdetr_dataset_config
from src.prepare_two_stage import export_records
from src.two_stage import bdd_checkpoint, run_stage


def test_bdd_all_conditions_keeps_daytime_and_negative_images_in_official_splits(tmp_path):
    for split in ('train', 'val'):
        folder = tmp_path / '100k' / split
        folder.mkdir(parents=True)
        entries = []
        for condition in ('clear', 'rainy'):
            name = f'{split}_{condition}.jpg'
            Image.new('RGB', (16, 8)).save(folder / name)
            entries.append({'name': name, 'attributes': {'weather': condition, 'timeofday': 'daytime'}, 'labels': []})
        (tmp_path / f'det_{split}.json').write_text(json.dumps(entries), encoding='utf-8')
    train = BDD100KDetection(tmp_path, 'train', include_all_conditions=True)
    val = BDD100KDetection(tmp_path, 'val', include_all_conditions=True)
    assert len(train) == len(val) == 2
    assert {r['condition'] for r in train.records} == {'other', 'rain'}
    assert all(not r['objects'] for r in train.records)
    assert {r['image_id'] for r in train.records}.isdisjoint({r['image_id'] for r in val.records})
    assert len(BDD100KDetection(tmp_path, 'train')) == 1


def record(path, filename, objects=None):
    return {'image_path': str(path), 'filename': filename, 'width': 16, 'height': 8,
            'objects': objects or []}


def test_export_retains_jpeg_bytes_negative_labels_and_shared_class_ids(tmp_path):
    source = tmp_path / 'source.jpg'
    Image.new('RGB', (16, 8)).save(source)
    original = source.read_bytes()
    train = record(source, 'other_bdd_train_1.png', [{'name': 'car', 'bbox': [4, 2, 8, 4]}])
    val = record(source, 'other_bdd_val_2.png')
    splits = {'train': [train], 'val': [val]}
    output = tmp_path / 'export'
    dataset_yaml = export_records(splits, output, {'source': 'bdd'})
    train_dir, val_dir, names = read_rtdetr_dataset_config(dataset_yaml)
    assert names == CLASSES
    dataset = RTDetrDataset(train_dir, None, 960)
    assert dataset.image_paths[0].suffix == '.jpg'
    assert dataset.image_paths[0].read_bytes() == original == source.read_bytes()
    annotations = dataset._load_annotations(dataset.image_paths[0], 16, 8)
    assert annotations[0]['category_id'] == 2
    assert annotations[0]['bbox'] == pytest.approx([4, 2, 8, 4])
    assert (output / 'labels/val/other_bdd_val_2.txt').read_text() == ''
    assert export_records(splits, output, {'source': 'bdd'}) == dataset_yaml
    with pytest.raises(ValueError, match='different export'):
        export_records(splits, output, {'source': 'acdc'})


def test_matching_class_checkpoint_preserves_all_weights(monkeypatch):
    from transformers import RTDetrV2ForObjectDetection
    from src.models.rtdetr import load_rtdetr_model
    trained = SimpleNamespace(config=SimpleNamespace(id2label=dict(enumerate(CLASSES)), eval_size=[640, 640],
                                                       anchor_image_size=[640, 640]), weights=object())
    calls = []

    def load(checkpoint):
        calls.append(checkpoint)
        return trained

    monkeypatch.setattr(RTDetrV2ForObjectDetection, 'from_pretrained', load)
    assert load_rtdetr_model('bdd_weights', CLASSES) is trained
    assert calls == ['bdd_weights']
    assert trained.config.eval_size is None


def test_stage_two_requires_completed_bdd_run_and_matching_classes(tmp_path):
    (tmp_path / 'configuration.json').write_text(json.dumps({'experiment': 'rtdetr'}))
    with pytest.raises(ValueError, match='bdd_pretrain'):
        bdd_checkpoint(tmp_path)
    (tmp_path / 'configuration.json').write_text(json.dumps({'experiment': 'bdd_pretrain'}))
    with pytest.raises(FileNotFoundError):
        bdd_checkpoint(tmp_path)
    checkpoint = tmp_path / 'best_model'
    checkpoint.mkdir()
    (checkpoint / 'model.safetensors').write_bytes(b'test')
    (checkpoint / 'config.json').write_text(json.dumps({'id2label': dict(enumerate(CLASSES))}))
    assert bdd_checkpoint(tmp_path) == checkpoint
    (checkpoint / 'config.json').write_text(json.dumps({'id2label': {'0': 'car'}}))
    with pytest.raises(ValueError, match='class order'):
        bdd_checkpoint(tmp_path)


def test_acdc_stage_starts_fresh_optimizer_from_bdd_weights(monkeypatch, tmp_path):
    import src.two_stage as pipeline
    monkeypatch.setattr(pipeline, 'read_rtdetr_dataset_config', lambda path: (None, None, CLASSES))
    run = tmp_path / 'acdc_run'
    run.mkdir()
    monkeypatch.setattr(pipeline, 'create_run_directory', lambda name: (run, 'now'))
    monkeypatch.setattr(pipeline, 'print_training_configuration', lambda *args: None)
    calls = []

    def train(config, dataset, directory, **kwargs):
        calls.append((config['checkpoint'], kwargs))
        (directory / 'best_model').mkdir()
        (directory / 'best_model/model.safetensors').write_bytes(b'test')
        return directory / 'best_model'

    monkeypatch.setattr(pipeline, 'train_experiment', train)
    progress = {'config_file': 'two_stage.yaml', 'stages': {}}
    run_stage('acdc_finetune', {'checkpoint': 'bdd_run/best_model'}, Path('ACDC.yaml'),
              progress, tmp_path / 'pipeline.json')
    assert calls == [('bdd_run/best_model', {})]  # No resume flag or BDD optimizer state.
    assert progress['stages']['acdc_finetune']['status'] == 'complete'
