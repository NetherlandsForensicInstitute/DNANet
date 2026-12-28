"""Tests for the CLI entry point."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Mapping

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import dnanet


def _compose(*overrides: str):
    workspace = Path(dnanet.__file__).parents[2]
    conf_dir = workspace / 'conf'

    with initialize_config_dir(config_dir=str(conf_dir), version_base=None):
        return compose(config_name='config', overrides=list(overrides))


class TestCLIImport:
    def test_main_importable(self):
        from dnanet.cli import main

        assert callable(main)

    def test_task_dispatch_train(self):
        """Verify the train task module is importable."""
        from dnanet.tasks.train import run

        assert callable(run)

    def test_task_dispatch_evaluate(self):
        """Verify the evaluate task module is importable."""
        from dnanet.tasks.evaluate import run

        assert callable(run)

    def test_task_dispatch_cross_validate(self):
        """Verify the cross_validate task module is importable."""
        from dnanet.tasks.cross_validate import run

        assert callable(run)


class TestConfigComposition:
    """Test that Hydra config groups compose correctly."""

    def test_master_config_defaults(self):
        """Verify the master config has expected defaults."""
        cfg = OmegaConf.load('conf/config.yaml')
        task_defaults = [
            d for d in cfg.defaults if isinstance(d, Mapping) and d.get('task') == 'train'
        ]
        assert len(task_defaults) == 1
        assert cfg.seed == 42
        assert cfg.verbosity == 'INFO'
        assert cfg.checkpoint is None

    def test_training_configs_have_type(self):
        """All training configs should have a 'type' field."""
        for name in ('segmentation', 'classification', 'reconstruction'):
            cfg = OmegaConf.load(f'conf/train/{name}.yaml')
            assert cfg.type == name

    def test_model_configs_have_architecture(self):
        """All model configs should have architecture._target_."""
        for name in ('unet', 'autoencoder', 'peak_classifier', 'peaknet'):
            cfg = OmegaConf.load(f'conf/model/{name}.yaml')
            assert 'architecture' in cfg
            assert '_target_' in cfg.architecture

    def test_train_group_override_composes(self):
        """The documented override key is the 'train' config group
        (conf/train/), which model configs pull in via
        ``/train@_global_.train``. There is no 'training' group; commands
        like ``training=segmentation`` or ``training.learning_rate=…``
        are rejected by Hydra."""
        cfg = _compose('task=train', 'model=unet', 'train=segmentation')
        assert cfg.train.type == 'segmentation'

        cfg = _compose('task=train', 'model=unet', 'train=classification')
        assert cfg.train.type == 'classification'

        cfg = _compose('task=train', 'model=unet', 'train.learning_rate=0.5')
        assert cfg.train.learning_rate == 0.5


class TestSplittingConfigs:
    """Test that splitting configs forward strategy kwargs consistently."""

    def test_dnanet_rd_default_split_is_genotype_aware(self):
        """Regression test: conf/data/dnanet_rd.yaml did not define
        ``genotype_aware``, so ``oc.select`` resolved to ``None``, which
        overrode the strategy's ``True`` default. The default R&D training
        split was therefore a plain random split per HID file, putting
        replicates that share donors on both sides of the split."""
        cfg = _compose('task=train', 'data=dnanet_rd')
        assert cfg.splitting.genotype_aware is True

    def test_splitting_configs_forward_the_same_strategy_kwargs(self):
        """train_val, train_val_test and cross_validate must forward
        ``stratify_noc`` and ``genotype_aware``; otherwise the three
        splitting configs behave differently for the same dataset."""
        for splitting in ('train_val', 'train_val_test', 'cross_validate'):
            cfg = _compose('task=train', 'data=dnanet_rd', f'splitting={splitting}')
            assert 'stratify_noc' in cfg.splitting, splitting
            assert 'genotype_aware' in cfg.splitting, splitting

    def test_fractional_splitting_configs_forward_test_set(self):
        """D5: train_val and train_val_test must forward ``test_set`` so an
        explicit holdout can be declared in the data config. cross_validate
        is k-fold based and must not carry it."""
        for splitting in ('train_val', 'train_val_test'):
            cfg = _compose('task=train', 'data=dnanet_rd', f'splitting={splitting}')
            assert 'test_set' in cfg.splitting, splitting
            assert cfg.splitting.test_set is None

        cfg = _compose('task=train', 'data=dnanet_rd', 'splitting=cross_validate')
        assert 'test_set' not in cfg.splitting

    def test_data_test_set_override_reaches_splitting(self):
        cfg = _compose(
            'task=train',
            'data=dnanet_rd',
            'splitting=train_val',
            'data.test_set=[1A2_A01_01,2A2_A01_02]',
        )
        assert cfg.splitting.test_set == ['1A2_A01_01', '2A2_A01_02']

    def test_group_by_replica_removed(self):
        """``group_by_replica`` was documented in the data configs but
        never read anywhere in src/."""
        for data in ('dnanet_rd', 'provedit', 'peaks_rd'):
            cfg = _compose('task=train', f'data={data}')
            assert 'group_by_replica' not in cfg.data, data
