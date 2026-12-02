"""BDD subset reproducibility and durable output restore across machines."""

import json
from pathlib import Path

import pytest
import yaml

from src.checkpoints import latest_epoch_snapshot, publish_epoch_snapshot
from src.prepare_two_stage import select_bdd_records
from src.two_stage import restore_pipeline, save_progress


def test_bdd_subset_is_reproducible_and_fills_weather_quotas():
    records = []
    for condition, count in [('fog', 5), ('night', 100), ('rain', 100), ('snow', 100), ('other', 100)]:
        for i in range(count):
            records.append({'image_id': f'{condition}_{i:03}', 'condition': condition,
                            'objects': [{'name': 'train' if i < 5 else 'car'}]})
    selected = select_bdd_records(records, 200, seed=8)
    assert selected == select_bdd_records(list(reversed(records)), 200, seed=8)
    assert len({r['image_id'] for r in selected}) == 200
    assert {c: sum(r['condition'] == c for r in selected) for c in ('fog','night','rain','snow','other')} == {
        'fog': 5, 'night': 70, 'rain': 25, 'snow': 25, 'other': 75}
    assert any(o['name'] == 'train' for r in selected for o in r['objects'])
    with pytest.raises(ValueError):
        select_bdd_records(records, 500)


def make_run(root, name='bdd_pretrain', run_name='old_run'):
    run = root / name / run_name
    (run / 'best_model').mkdir(parents=True)
    (run / 'last_model').mkdir()
    configuration = {'experiment': name, 'dataset_yaml': 'C:/old/data/ACDC.yaml',
                     'settings': {'checkpoint': 'C:/old/bdd/best_model'}}
    (run / 'configuration.json').write_text(json.dumps(configuration))
    (run / 'training.csv').write_text('epoch,train_loss\n1,8\n')
    for filename in ('best_model/model.safetensors', 'last_model/model.safetensors', 'last_model/training_state.pt'):
        (run / filename).write_bytes(b'valid saved file')
    return run


def test_incomplete_or_corrupt_snapshot_does_not_replace_previous_checkpoint(tmp_path):
    run = make_run(tmp_path / 'local')
    output = tmp_path / 'cloud'
    first = publish_epoch_snapshot(run, output, 1)
    run_output = output / run.parent.name / run.name
    assert latest_epoch_snapshot(run_output) == first
    second = publish_epoch_snapshot(run, output, 2)
    (second / 'last_model/training_state.pt').write_bytes(b'truncated')
    assert latest_epoch_snapshot(run_output) == first
    unfinished = run_output / 'epochs/epoch_0003_partial'
    unfinished.mkdir()
    (unfinished / 'model.safetensors').write_bytes(b'partial')
    assert latest_epoch_snapshot(run_output) == first
    with pytest.raises(ValueError, match='overlap'):
        publish_epoch_snapshot(run, run / 'output', 3)


def test_incomplete_local_checkpoint_is_not_published_as_complete(tmp_path):
    run = tmp_path / 'local/bdd_pretrain/run'
    run.mkdir(parents=True)
    with pytest.raises(ValueError, match='Incomplete checkpoint'):
        publish_epoch_snapshot(run, tmp_path / 'cloud', 1)
    assert latest_epoch_snapshot(tmp_path / 'cloud/bdd_pretrain/run') is None


def test_interrupted_copy_does_not_inherit_a_completion_marker(monkeypatch, tmp_path):
    import src.checkpoints as checkpoints
    run = make_run(tmp_path / 'local')
    (run / 'COMPLETE.json').write_text('{"epoch": 1}')
    original_copy = checkpoints.shutil.copytree

    def interrupted_copy(source, destination, **kwargs):
        monkeypatch.setattr(checkpoints.shutil, 'copytree', original_copy)
        original_copy(source, destination, **kwargs)
        raise OSError('Interrupted before publishing marker')

    monkeypatch.setattr(checkpoints.shutil, 'copytree', interrupted_copy)
    output = tmp_path / 'cloud'
    with pytest.raises(OSError, match='Interrupted'):
        publish_epoch_snapshot(run, output, 2)
    assert not list(output.rglob('COMPLETE.json'))


def test_completed_stage_is_preserved_across_successive_job_outputs(monkeypatch, tmp_path):
    import src.two_stage as runner
    import src.train as trainer
    from src.data import CLASSES
    run = make_run(tmp_path / 'local')
    progress = {'stages': {'bdd_pretrain': {'run': str(run), 'run_name': run.name, 'status': 'complete'}}}
    monkeypatch.setattr(runner, 'read_rtdetr_dataset_config', lambda _: (None, None, CLASSES))
    monkeypatch.setattr(trainer, 'load_training_state', lambda *args: {'epoch': 1})
    for name in ('first_job', 'next_job'):
        output = tmp_path / name
        runner.run_stage('bdd_pretrain', {'versioned_outputs': True}, tmp_path / 'data.yaml',
                         progress, tmp_path / 'pipeline.json', output)
        assert latest_epoch_snapshot(output / 'bdd_pretrain' / run.name) is not None
        assert json.loads((output / 'pipeline.json').read_text())['stages']['bdd_pretrain']['status'] == 'complete'


def test_restore_rewrites_dataset_and_stage_checkpoint_paths(monkeypatch, tmp_path):
    import src.two_stage as runner
    output, new_data = tmp_path / 'cloud', tmp_path / 'downloaded_data'
    stages = {}
    for name in ('bdd_pretrain', 'acdc_finetune'):
        run = make_run(tmp_path / 'old', name)
        publish_epoch_snapshot(run, output, 1)
        stages[name] = {'run': f'C:\\old\\runs\\{name}\\old_run', 'run_name': 'old_run',
                        'status': 'complete' if name == 'bdd_pretrain' else 'running'}
    progress = {'data_dir': 'C:/old/data', 'data_fingerprint': {'BDD': 'hash'}, 'stages': stages,
                'settings': {'bdd_pretrain': {}, 'acdc_finetune': {}}}
    local_progress = tmp_path / 'pipeline.json'
    save_progress(local_progress, progress, output)
    assert json.loads((output / 'pipeline.json').read_text()) == progress
    monkeypatch.setattr(runner, 'validate_datasets', lambda *args: {'BDD': 'hash'})

    def new_run(name):
        path = tmp_path / 'new' / name / 'restored'
        path.mkdir(parents=True)
        return path, 'now'

    monkeypatch.setattr(runner, 'create_run_directory', new_run)
    restored = restore_pipeline(output, new_data)
    for name, source in [('bdd_pretrain','BDD'),('acdc_finetune','ACDC')]:
        run = Path(restored['stages'][name]['run'])
        config = json.loads((run / 'configuration.json').read_text())
        assert config['dataset_yaml'] == str(new_data / source / 'ACDC.yaml')
        assert config['best_checkpoint'] == str(run / 'best_model')
        assert (run / 'last_model/training_state.pt').read_bytes() == b'valid saved file'
        if name == 'acdc_finetune':
            assert config['settings']['checkpoint'] == str(Path(restored['stages']['bdd_pretrain']['run']) / 'best_model')


def test_restore_rejects_different_data_selection(monkeypatch, tmp_path):
    import src.two_stage as runner
    (tmp_path / 'pipeline.json').write_text(json.dumps({'data_fingerprint': {'BDD': 'old'}, 'settings': {}}))
    monkeypatch.setattr(runner, 'validate_datasets', lambda *args: {'BDD': 'different'})
    with pytest.raises(ValueError, match='exact original dataset'):
        restore_pipeline(tmp_path, tmp_path / 'data')


def test_azure_templates_keep_data_separate_and_limit_job_duration():
    for filename in ('two_stage_40k.yml', 'two_stage_40k_resume.yml'):
        job = yaml.safe_load((Path('azure') / filename).read_text())
        assert job['inputs']['dataset']['path'] == '../data/RTDETR_BDD_ACDC'
        assert job['outputs']['runs']['mode'] == 'rw_mount'
        assert job['limits']['timeout'] == 48 * 3600
        assert '--output-dir ${{outputs.runs}}' in job['command']
    shared = yaml.safe_load(Path('configs/rtdetr_two_stage.yaml').read_text())
    bdd = shared['experiments']['bdd_pretrain']
    acdc = shared['experiments']['acdc_finetune']
    assert bdd['image_size'] == 1280 and bdd['batch_size'] == 8 and bdd['epochs'] == 30 and bdd['patience'] == 5
    assert acdc['image_size'] == 1920 and acdc['batch_size'] == 4 and acdc['epochs'] == 100 and acdc['patience'] == 10
    assert shared['shared']['effective_batch_size'] == 64
    assert 'bdd_train_images' not in bdd
