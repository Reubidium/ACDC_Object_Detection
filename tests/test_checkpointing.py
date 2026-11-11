"""Check deterministic continuation and protection of the previous snapshot."""

from copy import deepcopy
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.checkpointing import load_training_state, restore_training_state, save_training_state


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'last' / 'training_state.pt'
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)
        self.generator = torch.Generator().manual_seed(19)
        self.model, self.optimizer, self.scheduler, self.scaler = self.components()

    @staticmethod
    def components():
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.25), torch.nn.Linear(4, 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)
        scaler = torch.amp.GradScaler('cpu', enabled=True, growth_interval=1)
        return model, optimizer, scheduler, scaler

    @staticmethod
    def step(model, optimizer, scheduler, scaler, generator):
        order = torch.randperm(4, generator=generator)
        inputs = torch.arange(12, dtype=torch.float32).reshape(4, 3)[order] / 12
        inputs = inputs + random.random() + float(np.random.random())
        optimizer.zero_grad(set_to_none=True)
        loss = model(inputs).square().mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        return order, loss.detach()

    def save(self):
        save_training_state(self.path, model=self.model, optimizer=self.optimizer,
            scheduler=self.scheduler, scaler=self.scaler, generator=self.generator,
            epoch=1, best_map=.2, stale=0, history=[{'epoch': 1, 'val_map': .2}],
            config={'training': {'epochs': 4}}, dirs={'logs': self.temp.name},
            smoke_test=False, stopped_early=False, model_config={}, processor_config={})

    def test_resumed_update_matches_uninterrupted_update(self):
        self.step(self.model, self.optimizer, self.scheduler, self.scaler, self.generator)
        self.save()
        expected_order, expected_loss = self.step(
            self.model, self.optimizer, self.scheduler, self.scaler, self.generator)
        expected_weights = deepcopy(self.model.state_dict())
        expected_lr = self.optimizer.param_groups[0]['lr']
        expected_scaler = self.scaler.state_dict()
        # Initialization consumes RNG; restoring must happen after initialization.
        model, optimizer, scheduler, scaler = self.components()
        generator = torch.Generator().manual_seed(999)
        state = load_training_state(self.path.parent)
        restore_training_state(state, model, optimizer, scheduler, scaler, generator)
        actual_order, actual_loss = self.step(model, optimizer, scheduler, scaler, generator)
        torch.testing.assert_close(actual_order, expected_order, rtol=0, atol=0)
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, expected_weights[key], rtol=0, atol=0)
        self.assertEqual(optimizer.param_groups[0]['lr'], expected_lr)
        self.assertEqual(scaler.state_dict(), expected_scaler)
        self.assertEqual(state['epoch'], 1)
        self.assertEqual(state['history'], [{'epoch': 1, 'val_map': .2}])
        self.assertEqual(state['best_map'], .2)

    def test_failed_save_preserves_previous_complete_checkpoint(self):
        self.save()
        before = self.path.read_bytes()
        with patch('src.checkpointing.torch.save', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                self.save()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(self.path.with_name('training_state.pt.tmp').exists())

    def test_missing_legacy_state_has_actionable_error(self):
        with self.assertRaisesRegex(FileNotFoundError, 'model-only'):
            load_training_state(self.temp.name)

    def test_reject_unknown_format(self):
        self.path.parent.mkdir()
        torch.save({'format_version': 999}, self.path)
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            load_training_state(self.path)


if __name__ == '__main__':
    unittest.main()
