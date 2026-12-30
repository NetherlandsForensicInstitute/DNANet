"""End-to-end tests for the input transform used by the evaluate task."""

import pytest
from hydra.utils import instantiate
from torch.utils.data import ConcatDataset

from dnanet.tasks import train, evaluate
from tests.synthetic import TINY_RUN, SyntheticProfiles, compose_config
from dnanet.data.transformer import AlleleMetadataTransformer
from dnanet.modules.segmentation import SegmentationModule


@pytest.fixture
def seen_inputs(monkeypatch):
    """Inputs of every batch that reaches the segmentation module."""
    seen = []
    original = SegmentationModule._compute_loss_and_probabilities

    def spy(self, batch):
        seen.append(batch[0].detach().clone())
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
