"""Tests for the train-only transform and the public ``set_transform``."""

import sys
from unittest.mock import patch

import torch
import pytest

from tests.conftest import RD_DIR
from tests.synthetic import TINY_RUN, ScaleInput, SyntheticProfiles, compose_config
from dnanet.data.image import HIDImage
from dnanet.data.datamodule import DNANetDataModule
from dnanet.data.strategies import NFIRnDStrategy, PowerPlexFusion6CStrategy
from dnanet.data.hid_dataset import HIDDataset
from dnanet.data.transformer import SegmentationTransformer, PeakClassificationTransformer
from dnanet.data.peak_dataset import PeakWindowDataset
from dnanet.modules.segmentation import SegmentationModule


@pytest.fixture
def hid_dataset(tmp_path):
    return HIDDataset(
        root=RD_DIR,
        cache_dir=tmp_path / 'cache',
        scaling_strategy=PowerPlexFusion6CStrategy(),
        dataset_strategy=NFIRnDStrategy('DTH'),
    )


def _inputs(loader):
    return torch.cat([x for x, _ in loader])


class TestDataModule:
    def _modules(self, dataset, **kwargs):
        for transform in (None, ScaleInput(2)):
            module = DNANetDataModule(
                dataset, batch_size=4, shuffle_train=False, train_transform=transform, **kwargs
            )
            yield module

    def test_only_the_train_split_is_augmented(self):
        dataset = SyntheticProfiles(transform=SegmentationTransformer())
        plain, augmented = self._modules(dataset, val_fraction=0.2, test_fraction=0.2, seed=1)
        plain.setup('fit')
        augmented.setup('fit')
        assert torch.equal(
            _inputs(augmented.train_dataloader()), 2 * _inputs(plain.train_dataloader())
        )
        assert torch.equal(_inputs(augmented.val_dataloader()), _inputs(plain.val_dataloader()))
        assert torch.equal(_inputs(augmented.test_dataloader()), _inputs(plain.test_dataloader()))

    def test_whole_dataset_test_mode_is_not_augmented(self):
        dataset = SyntheticProfiles(transform=SegmentationTransformer())
        plain, augmented = self._modules(dataset)
        plain.setup('test')
        augmented.setup('test')
        assert torch.equal(_inputs(augmented.test_dataloader()), _inputs(plain.test_dataloader()))

    def test_iterable_peak_windows_are_supported(self, hid_dataset):
        """PeakWindowDataset has no ``__getitem__``/``__len__``, only ``__iter__``."""
        peaks = PeakWindowDataset(
            dataset_strategy=hid_dataset.dataset_strategy,
            base_dataset=hid_dataset,
            transform=PeakClassificationTransformer(include_marker=False),
        )
        plain, augmented = self._modules(peaks)
        plain.setup('fit')
        augmented.setup('fit')
        expected = _inputs(plain.train_dataloader())
        assert len(expected) > 0
        assert torch.equal(_inputs(augmented.train_dataloader()), 2 * expected)


def test_cross_validation_augments_train_folds_only(tmp_path, monkeypatch):
    """cross_validate builds its own loaders, so it must apply the option itself."""
    from dnanet.tasks import cross_validate

    seen = {'train': [], 'val': []}
    shared_step = SegmentationModule.compute_step_outputs

    def spy(self, batch):
        stage = 'train' if self.training else 'val'
        seen[stage].append(float(batch[0].max()))
        return shared_step(self, batch)

    monkeypatch.setattr(SegmentationModule, 'compute_step_outputs', spy)
    cfg = compose_config(
        'task=cross_validate',
        'splitting.k_folds=2',
        f'output_dir={tmp_path}',
        *TINY_RUN,
        '+train.data_module.train_transform={_target_: tests.synthetic.ScaleInput, factor: 10}',
    )
    cross_validate.run(cfg, SyntheticProfiles(transform=SegmentationTransformer()))

    limit = SyntheticProfiles.PEAK_RFU + 300
    assert min(seen['train']) >= 10 * SyntheticProfiles.PEAK_RFU
    assert max(seen['val']) <= limit


class TestSetTransform:
    def test_replaces_and_removes_the_item_transform(self, hid_dataset):
        hid_dataset.set_transform(lambda image: ('transformed', image.path.stem))
        assert hid_dataset[0] == ('transformed', hid_dataset.images[0].path.stem)
        hid_dataset.set_transform(None)
        assert isinstance(hid_dataset[0], HIDImage)

    def test_label_tool_removes_the_transform_through_the_public_method(self, monkeypatch):
        from dnanet.tools.dnannotator import cli

        class Delegating(SyntheticProfiles):
            """Dataset that keeps its transform elsewhere than in ``_transform``."""

            def set_transform(self, transform):
                self.current = transform

        dataset = Delegating()
        dataset.current = SegmentationTransformer()
        monkeypatch.setattr(
            sys, 'argv', ['dnanet-label', 'tools.user=a', 'tools.filepath=x', 'tools.compare=true']
        )
        with (
            patch.object(cli, 'instantiate', return_value=dataset),
            patch.object(cli, 'load_label_tool') as load,
        ):
            cli.main()
        assert load.call_args.kwargs['profile_data'].current is None
