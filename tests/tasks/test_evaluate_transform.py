"""End-to-end tests for the input transform used by the evaluate task."""

import sys

import numpy as np
import torch
import pytest
from omegaconf import OmegaConf
from hydra.utils import instantiate
from torch.utils.data import ConcatDataset

from dnanet.tasks import train, evaluate
from tests.synthetic import TINY_RUN, SyntheticProfiles, compose_config
from dnanet.data.splitting import dataset_splitter
from dnanet.data.transformer import AlleleMetadataTransformer
from dnanet.modules.segmentation import SegmentationModule


@pytest.fixture
def seen_inputs(monkeypatch):
    """Inputs of every batch that reaches the segmentation module."""
    seen = []
    original = SegmentationModule._compute_loss_and_probabilities

    def spy(self, batch):
        seen.append(batch[0].detach().cpu().clone())
        return original(self, batch)

    monkeypatch.setattr(SegmentationModule, '_compute_loss_and_probabilities', spy)
    return seen


def _train(output_dir, *overrides):
    """Train a tiny model on synthetic profiles and return its checkpoint."""
    cfg = compose_config(
        'task=train', 'splitting=train_val_test', f'output_dir={output_dir}', *TINY_RUN, *overrides
    )
    train.run(cfg, SyntheticProfiles(transform=instantiate(cfg.model.data_transform)))
    return next((output_dir / 'checkpoints').glob('*.ckpt'))


def _evaluate(checkpoint, output_dir, *overrides, dataset=None):
    cfg = compose_config(
        'task=evaluate',
        f'checkpoint="{checkpoint}"',
        f'output_dir={output_dir}',
        'evaluate.num_workers=0',
        '~evaluate.callbacks',
        *overrides,
    )
    dataset = dataset if dataset is not None else SyntheticProfiles()
    return evaluate.run(cfg, dataset), dataset


def test_active_transform_is_applied_to_every_part_of_a_concat_dataset(tmp_path, seen_inputs):
    checkpoint = _train(tmp_path / 'train')
    seen_inputs.clear()
    parts = [SyntheticProfiles(), SyntheticProfiles()]
    _evaluate(checkpoint, tmp_path / 'eval', dataset=ConcatDataset(parts))
    assert seen_inputs
    assert all(isinstance(part.transform, AlleleMetadataTransformer) for part in parts)


def test_active_transform_reaches_datasets_without_set_transform():
    class Legacy:
        _transform = None

    legacy, transform = Legacy(), object()
    evaluate._apply_active_transform(legacy, transform)
    assert legacy._transform is transform


SCALED = ('model.data_transform.log_scale=true', 'model.data_transform.max_rfu=33000')


@pytest.fixture
def scaled_checkpoint(tmp_path, seen_inputs):
    checkpoint = _train(tmp_path / 'train', *SCALED)
    assert max(float(x.max()) for x in seen_inputs) <= 1
    seen_inputs.clear()
    return checkpoint


def _expected_test_inputs(log_scale, max_rfu):
    """Scaled signals of the profiles in the test split, independent of the transformer."""
    dataset = SyntheticProfiles()
    _, _, test = dataset_splitter(dataset, **compose_config('splitting=train_val_test').splitting)
    x = np.stack([image.data for image in test]).astype(np.float64)
    if log_scale:
        x = np.log1p(np.clip(x, 0, max_rfu))
        return x / np.log1p(max_rfu) if max_rfu else x
    return np.clip(x / max_rfu, 0, 1) if max_rfu else x


def _assert_inputs(seen, *scaling):
    np.testing.assert_allclose(torch.cat(seen).numpy(), _expected_test_inputs(*scaling), rtol=1e-5)


def test_evaluation_uses_the_scaling_of_the_checkpoint(tmp_path, scaled_checkpoint, seen_inputs):
    _evaluate(scaled_checkpoint, tmp_path / 'eval')
    _assert_inputs(seen_inputs, True, 33000)
    # The saved config describes the evaluation that was actually run.
    saved = OmegaConf.load(tmp_path / 'eval' / 'config.yaml')
    assert saved.model.data_transform.log_scale is True
    assert saved.model.data_transform.max_rfu == 33000


def test_checkpoint_config_without_scaling_keys_gets_raw_input(tmp_path, seen_inputs):
    """Configs written before the options existed only list the transform's target."""
    checkpoint = _train(tmp_path / 'train')
    config_path = tmp_path / 'train' / 'config.yaml'
    config = OmegaConf.load(config_path)
    config.model.data_transform = {'_target_': config.model.data_transform._target_}
    OmegaConf.save(config, config_path)
    seen_inputs.clear()
    _evaluate(checkpoint, tmp_path / 'eval')
    _assert_inputs(seen_inputs, False, None)


@pytest.mark.parametrize(
    ('override', 'scaling'),
    [
        ('model.data_transform.log_scale=false', (False, 33000)),
        ('model.data_transform.max_rfu=20000', (True, 20000)),
        (
            'model.data_transform={_target_: dnanet.data.transformer.SegmentationTransformer,'
            'log_scale: false, max_rfu: null}',
            (False, None),
        ),
    ],
)
def test_command_line_override_wins(
    tmp_path, scaled_checkpoint, seen_inputs, monkeypatch, override, scaling
):
    """Run through the real CLI entry point, which is what makes overrides known to Hydra."""
    from dnanet import cli

    # The CLI replaces all log handlers, including the one pytest removes afterwards.
    monkeypatch.setattr(cli.dnanet_logging, 'configure', lambda **kwargs: None)
    monkeypatch.setattr(evaluate, 'instantiate', _synthetic_dataset(evaluate.instantiate))
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'dnanet',
            'task=evaluate',
            f'checkpoint="{scaled_checkpoint}"',
            f'hydra.run.dir={tmp_path / "eval"}',
            'evaluate.num_workers=0',
            '~evaluate.callbacks',
            override,
        ],
    )
    cli.main()
    _assert_inputs(seen_inputs, *scaling)


def _synthetic_dataset(instantiate_):
    """Serve synthetic profiles instead of the dataset named in the config."""

    def wrapper(config, *args, **kwargs):
        if str(config.get('_target_', '')).endswith('HIDDataset'):
            return SyntheticProfiles()
        return instantiate_(config, *args, **kwargs)

    return wrapper
