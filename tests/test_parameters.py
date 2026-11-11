"""Check that the experiment config selects the intended model and splits."""

import unittest
from src.utils import load_config, PROJECT_ROOT


class ExperimentConfigTests(unittest.TestCase):
    def test_first_experiment(self):
        config = load_config(PROJECT_ROOT / 'configs/rtdetr.yaml')
        self.assertEqual(config['model']['checkpoint'], 'PekingU/rtdetr_v2_r18vd')
        self.assertEqual(config['model']['num_labels'], 8)
        self.assertEqual(config['data']['train_split'], 'train')
        self.assertEqual(config['data']['val_split'], 'val')
        self.assertEqual(config['training']['batch_size'] * config['training']['accumulation_steps'], 8)


if __name__ == '__main__':
    unittest.main()
