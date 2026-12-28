"""Tests for the evaluation task."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from omegaconf import OmegaConf, DictConfig

from dnanet.tasks.evaluate import run, resolve_splitting_args


if TYPE_CHECKING:
    from pathlib import Path


def test_empty_splitting_means_evaluate_whole_dataset():
    """``splitting={}`` must resolve to no splitting arguments (whole dataset).

    Regression test for the walrus-precedence bug where
    ``splitting_args := cfg.get('splitting') == {}`` bound a bool instead of
    the dict, crashing the later ``**splitting_args`` expansion.
    """
    cfg = OmegaConf.create({'splitting': {}})
    checkpoint_cfg = OmegaConf.create({'splitting': {'val_fraction': 0.2}})

    assert resolve_splitting_args(cfg, checkpoint_cfg) == {}


def test_explicit_splitting_takes_precedence_over_checkpoint():
    cfg = OmegaConf.create({'splitting': {'val_fraction': 0.3, 'seed': 7}})
    checkpoint_cfg = OmegaConf.create({'splitting': {'val_fraction': 0.2}})

    assert resolve_splitting_args(cfg, checkpoint_cfg) == {'val_fraction': 0.3, 'seed': 7}


def test_falls_back_to_checkpoint_splitting():
    cfg = OmegaConf.create({})
    checkpoint_cfg = OmegaConf.create({'splitting': {'val_fraction': 0.2}})

    assert resolve_splitting_args(cfg, checkpoint_cfg) == {'val_fraction': 0.2}


def test_missing_splitting_raises():
    cfg = OmegaConf.create({})
    checkpoint_cfg = OmegaConf.create({})

    with pytest.raises(ValueError):
        resolve_splitting_args(cfg, checkpoint_cfg)


# ---------------------------------------------------------------------------
# A2: save_predictions must use the test split, not the train split
# ---------------------------------------------------------------------------


class _FakeDataModule:
    """DataModule double with distinguishable dataloaders."""

    def setup(self, stage: str) -> None:
        del stage

    def train_dataloader(self) -> str:
        return 'train-loader'

    def test_dataloader(self) -> str:
        return 'test-loader'


class _FakeTrainer:
    """Trainer double: predictions are derived from the dataloader it receives.

    Test-split predictions are 7.0, train-split predictions are -1.0, so the
    contents of the saved prediction files reveal which split was used.
    """

    logger = None

    def __init__(self, **kwargs) -> None:
        del kwargs
        self.predicted_loader = None

    def test(self, model, dataloaders):
        del model, dataloaders
        return [{'test/mse': 0.5}]

    def predict(self, model, dataloaders, return_predictions):
        del model, return_predictions
        self.predicted_loader = dataloaders
        value = 7.0 if dataloaders == 'test-loader' else -1.0
        return [np.full(3, value, dtype=np.float32)]


def _make_evaluate_cfg(tmp_path: Path, checkpoint_cfg: dict) -> DictConfig:
    checkpoint_dir = tmp_path / 'run'
    checkpoint_dir.mkdir()
    OmegaConf.save(OmegaConf.create(checkpoint_cfg), checkpoint_dir / 'config.yaml')
    return OmegaConf.create(
        {
            'seed': 42,
            'output_dir': str(tmp_path / 'out'),
            'checkpoint': str(checkpoint_dir / 'checkpoints' / 'model.ckpt'),
            'splitting': {},
            'evaluate': {
                'metrics': {'_target_': 'torchmetrics.MeanSquaredError'},
                'lightning_module': 'dnanet.modules.segmentation.SegmentationModule',
                'save_predictions': True,
                'batch_size': 1,
                'num_workers': 0,
            },
        }
    )


def test_saved_predictions_come_from_the_test_split(tmp_path):
    """Regression test: save_predictions used ``train_dataloader()`` (FIXME),
    which is None after ``setup('test')`` or silently the wrong split."""
    cfg = _make_evaluate_cfg(
        tmp_path,
        {
            'model': {'architecture': {'_target_': 'x'}, 'loss': {'_target_': 'x'}},
            'train': {'data_module': {'_target_': 'x'}},
            'splitting': {'val_fraction': 0.2},
        },
    )
    fake_trainer = _FakeTrainer()

    with (
        patch(
            'dnanet.tasks.evaluate.instantiate',
            side_effect=[MagicMock(), MagicMock(), MagicMock(), _FakeDataModule()],
        ),
        patch('dnanet.tasks.evaluate.get_class', return_value=MagicMock()),
        patch('dnanet.tasks.evaluate.L.Trainer', return_value=fake_trainer),
    ):
        run(cfg, dataset=MagicMock())

    saved = list((tmp_path / 'out' / 'predictions').glob('prediction_*.npy'))
    assert saved, 'no prediction files were saved'
    assert np.all(np.load(saved[0]) == 7.0), 'saved predictions did not come from the test split'
