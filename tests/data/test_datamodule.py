"""Tests for the generic DNANetDataModule."""

from __future__ import annotations

import random

import numpy as np
import torch
import pytest
from torch.utils.data import Dataset, ConcatDataset

from dnanet.data.image import HIDImage
from dnanet.data.dataset import TransformableDataset
from dnanet.core.annotation import ScanpointAnnotation
from dnanet.data.datamodule import DNANetDataModule
from dnanet.data.transformer import CombinedTransformer, SegmentationTransformer


class SplitStrategy:
    """Strategy double that delegates splitting to the dataset under test."""

    @staticmethod
    def split(dataset, fraction: float, seed: int | None = None, **kwargs):
        del kwargs
        return dataset.split(fraction=fraction, seed=seed)


class SplitPreservingDataset(Dataset, TransformableDataset):
    """Test-local dataset double that keeps transforms across splits."""

    def __init__(self, data, transform=None, dataset_strategy=None) -> None:
        self._data = list(data)
        self._transform = transform
        self._dataset_strategy = dataset_strategy or SplitStrategy()

    @property
    def images(self) -> list[HIDImage]:
        return self._data

    @property
    def transform(self):
        return self._transform

    @property
    def dataset_strategy(self):
        return self._dataset_strategy

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, index: int):
        item = self._data[index]
        if self.transform is not None:
            return self.transform(item)
        return item

    def split(
        self,
        fraction: float,
        seed: int | None = None,
    ) -> tuple['SplitPreservingDataset', 'SplitPreservingDataset']:
        shuffled = random.Random(seed).sample(self._data, len(self._data))
        split_idx = int(len(shuffled) * fraction)
        return (
            SplitPreservingDataset(
                shuffled[:split_idx],
                transform=self.transform,
                dataset_strategy=self.dataset_strategy,
            ),
            SplitPreservingDataset(
                shuffled[split_idx:],
                transform=self.transform,
                dataset_strategy=self.dataset_strategy,
            ),
        )


def _make_fake_image(
    scaling_strategy,
    dataset_strategy,
    name: str = 'fake.hid',
    num_dyes: int = 5,
    signal_length: int = 100,
    with_annotation: bool = True,
) -> HIDImage:
    img = HIDImage(
        path=name,
        scaling_strategy=scaling_strategy,
        load_in_memory=True,
    )
    img._data = np.random.default_rng().random((num_dyes, signal_length, 1)).astype(np.float32)
    if with_annotation:
        mask = np.zeros((num_dyes, signal_length, 1), dtype=np.int8)
        mask[0, 10:20, 0] = 1
        img.annotation = ScanpointAnnotation(data=mask)
    return img


@pytest.fixture
def segmentation_dataset(ppf6c_kit, nfi_rnd_dataset) -> SplitPreservingDataset:
    images = [_make_fake_image(ppf6c_kit, nfi_rnd_dataset, f'fake_{i}.hid') for i in range(10)]
    return SplitPreservingDataset(
        images,
        transform=SegmentationTransformer(),
        dataset_strategy=SplitStrategy(),
    )


@pytest.fixture
def combined_transformer_dataset(ppf6c_kit, nfi_rnd_dataset) -> SplitPreservingDataset:
    images = [_make_fake_image(ppf6c_kit, nfi_rnd_dataset, f'fake_{i}.hid') for i in range(10)]
    return SplitPreservingDataset(
        images,
        transform=CombinedTransformer(),
        dataset_strategy=SplitStrategy(),
    )


@pytest.fixture
def unlabeled_segmentation_dataset(ppf6c_kit, nfi_rnd_dataset) -> SplitPreservingDataset:
    images = [
        _make_fake_image(ppf6c_kit, nfi_rnd_dataset, f'fake_{i}.hid', with_annotation=False)
        for i in range(10)
    ]
    return SplitPreservingDataset(
        images,
        transform=SegmentationTransformer(),
        dataset_strategy=SplitStrategy(),
    )


class TestDNANetDataModule:
    def test_segmentation_transform_batches_tensor_pairs(
        self,
        segmentation_dataset: SplitPreservingDataset,
    ) -> None:
        dm = DNANetDataModule(segmentation_dataset, batch_size=4, val_fraction=0.2, seed=42)
        dm.setup('fit')
        x, y = next(iter(dm.train_dataloader()))
        assert x.shape[0] <= 4
        assert x.shape[1:] == (5, 100, 1)
        assert y.shape == x.shape

    def test_segmentation_transform_zeros_targets_without_annotations(
        self,
        unlabeled_segmentation_dataset: SplitPreservingDataset,
    ) -> None:
        dm = DNANetDataModule(
            unlabeled_segmentation_dataset,
            batch_size=4,
            val_fraction=0.2,
            seed=42,
        )
        dm.setup('fit')
        _, y = next(iter(dm.train_dataloader()))
        assert torch.all(y == 0)

    def test_concat_dataset_transform(self, segmentation_dataset) -> None:
        concat_dataset = ConcatDataset(datasets=[segmentation_dataset, segmentation_dataset])
        assert len(concat_dataset) == 20

        dm = DNANetDataModule(
            concat_dataset,
            batch_size=4,
            val_fraction=0.2,
            seed=42,
        )
        dm.setup('fit')
        assert len(dm._train_dataset) == 20 * 0.8
        assert 'TransformDataCallable.collate_fn' in str(dm._collate_fn)

    def test_concat_dataset_transform_raises(
        self, segmentation_dataset, combined_transformer_dataset
    ) -> None:
        concat_dataset = ConcatDataset(datasets=[segmentation_dataset, combined_transformer_dataset])
        assert len(concat_dataset) == 20

        dm = DNANetDataModule(
            concat_dataset,
            batch_size=4,
            val_fraction=0.2,
            seed=42,
        )
        with pytest.raises(ValueError, match='Found multiple collate functions for ConcatDataset'):
            dm.setup('fit')

    def test_setup_unsupported_stage_does_not_raise(self) -> None:
        """Regression test: setup() referenced ``logger`` without importing it,
        so any unsupported stage (e.g. trainer.validate) raised NameError
        instead of logging a warning."""
        dm = DNANetDataModule(SplitPreservingDataset([]), batch_size=1)
        dm.setup('validate')
        dm.setup('predict')


class TestTrainTransform:
    def test_train_transform_applies_only_to_train_split(
        self,
        segmentation_dataset: SplitPreservingDataset,
    ) -> None:
        """Regression test: augmentation had no train-only home — the transform
        lives on the dataset, so train and val Subsets share it and any
        augmentation also runs on validation (and test). A ``train_transform``
        passed to the datamodule must apply to the train split only."""
        dm_plain = DNANetDataModule(
            segmentation_dataset,
            batch_size=4,
            val_fraction=0.2,
            seed=42,
            shuffle_train=False,
        )
        dm_plain.setup('fit')
        x_plain_train, _ = next(iter(dm_plain.train_dataloader()))
        x_plain_val, _ = next(iter(dm_plain.val_dataloader()))

        dm_aug = DNANetDataModule(
            segmentation_dataset,
            batch_size=4,
            val_fraction=0.2,
            seed=42,
            shuffle_train=False,
            train_transform=lambda pair: (pair[0] * 2, pair[1]),
        )
        dm_aug.setup('fit')
        x_train, _ = next(iter(dm_aug.train_dataloader()))
        x_val, _ = next(iter(dm_aug.val_dataloader()))

        assert torch.equal(x_val, x_plain_val), 'validation split must not be augmented'
        assert torch.equal(x_train, x_plain_train * 2), 'train inputs must be augmented'

    def test_train_transform_not_applied_in_whole_dataset_test_mode(
        self,
        segmentation_dataset: SplitPreservingDataset,
    ) -> None:
        """Regression test (review): with no splitting kwargs, setup('test')
        uses the entire dataset as the test set. Augmentation must not wrap
        it — the train transform applies to train items only."""
        dm_plain = DNANetDataModule(segmentation_dataset, batch_size=2)
        dm_plain.setup('test')
        x_plain, _ = next(iter(dm_plain.test_dataloader()))

        dm_aug = DNANetDataModule(
            segmentation_dataset,
            batch_size=2,
            train_transform=lambda pair: (pair[0] * 2, pair[1]),
        )
        dm_aug.setup('test')
        x_aug, _ = next(iter(dm_aug.test_dataloader()))

        assert torch.equal(x_plain, x_aug), 'whole-dataset test mode must not augment'
