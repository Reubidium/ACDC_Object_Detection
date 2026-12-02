"""Learning-rate groups, warmup/decay boundaries, and interrupted schedules."""

import copy
import io

import pytest
import torch
from torch import nn

from src.optimization import build_rtdetr_optimizer, build_rtdetr_scheduler, resolve_warmup_steps


def settings(**overrides):
    return dict(learning_rate=1e-4, backbone_learning_rate=1e-5, weight_decay=5e-4,
                lr_schedule='cosine', warmup_steps=4, min_lr_ratio=0.1, **overrides)


def model():
    network = nn.Module()
    network.backbone = nn.Linear(2, 2)
    network.head = nn.Linear(2, 1)
    return network


def update(network, optimizer, scheduler):
    optimizer.zero_grad(set_to_none=True)
    sum(parameter.sum() for parameter in network.parameters()).backward()
    optimizer.step()
    scheduler.step()


def test_all_trainable_parameters_grouped_once_including_wrapped_backbone():
    network = nn.Module()
    network.detector = model()
    network.frontend = nn.Linear(2, 2)
    network.detector.backbone.bias.requires_grad_(False)
    optimizer = build_rtdetr_optimizer(network, settings())
    groups = optimizer.param_groups
    assert [group['name'] for group in groups] == ['detector', 'backbone']
    assigned = [id(parameter) for group in groups for parameter in group['params']]
    assert len(assigned) == len(set(assigned))
    assert set(assigned) == {id(p) for p in network.parameters() if p.requires_grad}
    assert {id(p) for p in groups[1]['params']} == {id(network.detector.backbone.weight)}
    assert groups[1]['lr'] / groups[0]['lr'] == pytest.approx(0.1)


def test_cosine_warmup_peak_midpoint_floor_and_constant_group_ratio():
    network = model()
    optimizer = build_rtdetr_optimizer(network, settings())
    scheduler = build_rtdetr_scheduler(optimizer, settings(), total_updates=12)
    observed = []
    for step in range(15):
        observed.append(optimizer.param_groups[0]['lr'])
        assert optimizer.param_groups[1]['lr'] == pytest.approx(observed[-1] * 0.1)
        update(network, optimizer, scheduler)
    assert observed[0] == 0
    assert observed[2] == pytest.approx(5e-5)
    assert observed[4] == pytest.approx(1e-4)
    assert observed[8] == pytest.approx(5.5e-5)
    assert observed[12:] == pytest.approx([1e-5] * 3)
    assert observed[4:13] == sorted(observed[4:13], reverse=True)


def test_checkpoint_restores_next_learning_rates_and_adam_state():
    network = model()
    optimizer = build_rtdetr_optimizer(network, settings())
    scheduler = build_rtdetr_scheduler(optimizer, settings(), 12)
    for _ in range(7):
        update(network, optimizer, scheduler)
    buffer = io.BytesIO()
    torch.save({'model': network.state_dict(), 'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict()}, buffer)
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True)
    restored = model()
    restored.load_state_dict(saved['model'])
    restored_optimizer = build_rtdetr_optimizer(restored, settings())
    restored_scheduler = build_rtdetr_scheduler(restored_optimizer, settings(), 12)
    restored_optimizer.load_state_dict(saved['optimizer'])
    restored_scheduler.load_state_dict(saved['scheduler'])
    for _ in range(5):
        update(network, optimizer, scheduler)
        update(restored, restored_optimizer, restored_scheduler)
        assert restored_scheduler.get_last_lr() == pytest.approx(scheduler.get_last_lr())
        for actual, expected in zip(restored.parameters(), network.parameters(), strict=True):
            torch.testing.assert_close(actual, expected)


def test_warmup_epochs_scale_with_the_dataset_and_decay_linearly_to_zero():
    assert resolve_warmup_steps({"warmup_epochs": 3, "warmup_steps": 2000}, 10) == 30
    assert resolve_warmup_steps({"warmup_steps": 80}, 10) == 80
    with pytest.raises(ValueError, match="warmup_epochs"):
        resolve_warmup_steps({"warmup_epochs": -1}, 10)
    config = {"learning_rate": 1e-4, "weight_decay": 5e-4, "lr_schedule": "linear", "warmup_steps": 3}
    network = model()
    optimizer = build_rtdetr_optimizer(network, config)
    scheduler = build_rtdetr_scheduler(optimizer, config, 9)
    observed = [optimizer.param_groups[0]["lr"]]
    for _ in range(9):
        update(network, optimizer, scheduler)
        observed.append(optimizer.param_groups[0]["lr"])
    assert len(optimizer.param_groups) == 1
    assert observed[0] == 0
    assert observed[3] == pytest.approx(1e-4)
    assert observed[9] == pytest.approx(0)


def test_old_run_settings_keep_single_group_and_linear_decay():
    legacy = {'learning_rate': 1e-4, 'weight_decay': 5e-4, 'warmup_steps': 2}
    network = model()
    optimizer = build_rtdetr_optimizer(network, legacy)
    scheduler = build_rtdetr_scheduler(optimizer, legacy, 6)
    observed = []
    for _ in range(7):
        observed.append(optimizer.param_groups[0]['lr'])
        update(network, optimizer, scheduler)
    assert len(optimizer.param_groups) == 1
    assert observed == pytest.approx([0, 5e-5, 1e-4, 7.5e-5, 5e-5, 2.5e-5, 0])


@pytest.mark.parametrize('key,value', [('lr_schedule', 'bad'), ('warmup_steps', -1),
                                      ('min_lr_ratio', -0.1), ('min_lr_ratio', float('nan'))])
def test_invalid_schedules_fail(key, value):
    config = settings()
    config[key] = value
    optimizer = build_rtdetr_optimizer(model(), config)
    with pytest.raises(ValueError):
        build_rtdetr_scheduler(optimizer, config, 12)


def test_cosine_requires_time_after_warmup():
    optimizer = build_rtdetr_optimizer(model(), settings())
    with pytest.raises(ValueError, match='smaller than total'):
        build_rtdetr_scheduler(optimizer, settings(), 4)
