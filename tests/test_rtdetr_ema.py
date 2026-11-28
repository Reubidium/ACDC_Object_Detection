"""EMA math, buffers, successful optimizer updates, and checkpoint continuity."""

import io
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from src.ema import DetectionEMA, build_rtdetr_ema
from src.train import train_loop


def test_ema_is_independent_frozen_and_averages_buffers():
    model = nn.BatchNorm1d(2)
    ema = DetectionEMA(model, decay=0.5, warmup_updates=0)
    with torch.no_grad():
        model.weight.fill_(3)
        model.running_mean.fill_(4)
        model.num_batches_tracked.fill_(7)
    ema.update(model)
    torch.testing.assert_close(ema.averaged_model.weight, torch.full((2,), 2.0))
    torch.testing.assert_close(ema.averaged_model.running_mean, torch.full((2,), 2.0))
    assert ema.averaged_model.num_batches_tracked.item() == 7
    assert model.weight[0].item() == 3
    assert not ema.averaged_model.training
    assert all(not p.requires_grad for p in ema.averaged_model.parameters())


def test_warmup_makes_early_ema_follow_training_weights():
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    ema = DetectionEMA(model, decay=0.9999, warmup_updates=2000)
    with torch.no_grad():
        model.weight.fill_(1)
    ema.update(model)
    assert ema.averaged_model.weight.item() > 0.999
    assert ema.updates == 1


def test_shared_detection_heads_are_averaged_once():
    model = nn.Module()
    model.head = nn.Linear(1, 1, bias=False)
    model.decoder_head = model.head
    with torch.no_grad():
        model.head.weight.zero_()
    ema = DetectionEMA(model, decay=0.5, warmup_updates=0)
    with torch.no_grad():
        model.head.weight.fill_(1)
    ema.update(model)
    assert ema.averaged_model.head is ema.averaged_model.decoder_head
    assert ema.averaged_model.head.weight.item() == pytest.approx(0.5)


def test_saved_ema_restores_identical_future_averages():
    model = nn.Linear(1, 1)
    settings = {'use_ema': True, 'ema_decay': 0.9, 'ema_warmup_updates': 4}
    ema = build_rtdetr_ema(model, settings)
    for _ in range(3):
        with torch.no_grad():
            model.weight.add_(1)
        ema.update(model)
    buffer = io.BytesIO()
    torch.save({'ema': ema.state_dict()}, buffer)
    buffer.seek(0)
    restored = build_rtdetr_ema(model, settings, torch.load(buffer, weights_only=True))
    for _ in range(4):
        with torch.no_grad():
            model.weight.add_(1)
        ema.update(model)
        restored.update(model)
        torch.testing.assert_close(restored.averaged_model.weight, ema.averaged_model.weight)
    assert restored.updates == ema.updates == 7


def test_legacy_runs_remain_disabled_and_incompatible_resume_fails():
    model = nn.Linear(1, 1)
    assert build_rtdetr_ema(model, {}, {'epoch': 14}) is None
    with pytest.raises(ValueError, match='No EMA state'):
        build_rtdetr_ema(model, {'use_ema': True}, {'epoch': 14})
    ema = build_rtdetr_ema(model, {'use_ema': True})
    with pytest.raises(ValueError, match='saved use_ema'):
        build_rtdetr_ema(model, {}, {'ema': ema.state_dict()})
    with pytest.raises(ValueError, match='settings differ'):
        build_rtdetr_ema(model, {'use_ema': True, 'ema_decay': 0.8}, {'ema': ema.state_dict()})


@pytest.mark.parametrize('decay,warmup', [(1.0, 1), (-0.1, 1), (float('nan'), 1), (0.9, -1)])
def test_invalid_settings_fail(decay, warmup):
    with pytest.raises(ValueError):
        DetectionEMA(nn.Linear(1, 1), decay=decay, warmup_updates=warmup)


@pytest.mark.parametrize('skip_first,expected', [(False, 3), (True, 2)])
def test_training_updates_ema_only_after_successful_accumulated_optimizer_steps(skip_first, expected):
    class Detector(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def forward(self, pixel_values, labels):
            return SimpleNamespace(loss=self.weight * pixel_values.mean())

    class Batches:
        batch_size = 1
        dataset = range(5)

        def __len__(self):
            return 5

        def __iter__(self):
            for _ in self.dataset:
                yield {'pixel_values': torch.ones(1, 3, 2, 2),
                       'labels': [{'class_labels': torch.tensor([0])}]}

    class Scaler:
        count = 0
        value = 8.0

        def is_enabled(self):
            return False

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            pass

        def get_scale(self):
            return self.value

        def step(self, optimizer):
            if not (skip_first and self.count == 0):
                optimizer.step()

        def update(self):
            if skip_first and self.count == 0:
                self.value /= 2
            self.count += 1

    model = Detector()
    ema = DetectionEMA(model, decay=0.5, warmup_updates=0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    train_loop(Batches(), model, optimizer, scheduler, Scaler(), 'cpu',
               {'effective_batch_size': 2, 'batch_size': 1, 'max_grad_norm': 10}, ema=ema)
    assert ema.updates == scheduler.last_epoch == expected
    assert model.weight.item() == pytest.approx(1 - 0.1 * expected)
    assert model.weight < ema.averaged_model.weight < 1


def test_trainer_validates_and_saves_ema_but_keeps_raw_resume_weights(monkeypatch, tmp_path):
    from src.data import CLASSES
    from src.train import read_training_settings, train_rtdetr

    class Detector(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(1, 1)
            self.head = nn.Linear(1, 1)

        def save_pretrained(self, path):
            path.mkdir(parents=True, exist_ok=True)
            torch.save(self.state_dict(), path / 'weights.pt')

    class Processor:
        def save_pretrained(self, path):
            (path / 'processor.json').write_text('{}')

    train_dir, val_dir = tmp_path / 'images/train', tmp_path / 'images/val'
    for folder in (train_dir, val_dir):
        folder.mkdir(parents=True)
        (folder / 'fog_1.png').touch()
    monkeypatch.setattr('src.data.read_rtdetr_dataset_config', lambda _: (train_dir, val_dir, CLASSES))
    monkeypatch.setattr('transformers.RTDetrImageProcessor.from_pretrained', lambda *a, **k: Processor())
    monkeypatch.setattr('src.models.rtdetr.prepare_rtdetr', lambda *a, **k: Detector())
    monkeypatch.setattr('torchmetrics.detection.MeanAveragePrecision', lambda **k: object())

    def train(loader, model, *args, ema):
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(2)
            for parameter in ema.averaged_model.parameters():
                parameter.fill_(1)
        ema.updates = 1
        return 2.0

    def evaluate(loader, model, *args):
        assert not model.training
        assert all(torch.all(p == 1) for p in model.parameters())
        return 0.3, 0.5

    monkeypatch.setattr('src.train.train_loop', train)
    monkeypatch.setattr('src.metrics.eval_loop', evaluate)
    shared, experiments = read_training_settings('configs/vit_baseline.yaml')
    settings = dict(shared, **experiments['rtdetr'])
    settings.update(epochs=1, warmup_steps=0, batch_size=1, effective_batch_size=1,
                    device='cpu', dataloader_workers=0, plots=False, fog_oversample=1)
    run = tmp_path / 'run'
    run.mkdir()
    best = train_rtdetr(settings, tmp_path / 'ACDC.yaml', run)
    best_weights = torch.load(best / 'weights.pt', weights_only=True)
    last_weights = torch.load(run / 'last_model/weights.pt', weights_only=True)
    state = torch.load(run / 'last_model/training_state.pt', weights_only=True)
    assert all(torch.all(value == 1) for value in best_weights.values())
    assert all(torch.all(value == 2) for value in last_weights.values())
    assert state['ema']['updates'] == 1
    assert all(torch.all(value == 1) for value in state['ema']['weights'].values())
