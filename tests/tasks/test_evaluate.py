"""Tests for the evaluation task."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from dnanet.tasks.evaluate import resolve_splitting_args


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
