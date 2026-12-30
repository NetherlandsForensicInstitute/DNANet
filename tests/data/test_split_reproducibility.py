"""Pin the exact splits that the dataset strategies draw for a given seed.

Splits are not stored with a checkpoint: evaluation re-creates them from the seed. If an upgrade
of scikit-learn or numpy (or a change in a strategy) moves samples between subsets, a model is
silently tested on profiles it was trained on. A failure here means that splits of existing
experiments can no longer be reproduced, so do not just update the expected indices.
"""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from dnanet.data.strategies.datasets.nfi_rnd import NFIRnDStrategy
from dnanet.data.strategies.datasets.provedit import ProvedItStrategy


SEED = 42  # default in conf/config.yaml


class FakeDataset:
    """The part of a ``HIDDataset`` that splitting uses: the image paths and the length."""

    def __init__(self, paths: list[str]):
        self.images = [SimpleNamespace(path=Path(path)) for path in paths]

    def __len__(self) -> int:
        return len(self.images)


@pytest.fixture
def provedit() -> FakeDataset:
    """20 profiles: 10 with two contributors, 6 with three and 4 with four."""
    contributors = ['31_32'] * 10 + ['31_32_33'] * 6 + ['31_32_33_34'] * 4
    return FakeDataset(
        [f'A{i:02}_RD14-0003-{ids}-1;1-M2c-0.03GF.hid' for i, ids in enumerate(contributors)]
    )


@pytest.fixture
def nfi_rnd() -> FakeDataset:
    """Six mixture datasets of 1 to 6 profiles."""
    return FakeDataset(
        [
            f'/data/Mixture dataset {group}/Inj5/{replica}A2_A01_01.hid'
            for group in range(1, 7)
            for replica in range(1, group + 1)
        ]
    )


def _indices(subsets) -> list[list[int]]:
    return [[int(i) for i in subset.indices] for subset in subsets]


def _validation_indices(folds) -> list[list[int]]:
    """Return the validation indices per fold, after checking that training has the rest."""
    for train, val in folds:
        assert sorted([*train.indices, *val.indices]) == list(range(len(train.dataset)))
    return _indices(val for _, val in folds)


class TestStrategySplits:
    def test_stratified_fraction(self, provedit):
        """train_test_split with ``stratify``, twice."""
        subsets = ProvedItStrategy.split(provedit, fraction=0.6, test_fraction=0.2, seed=SEED)
        assert _indices(subsets) == [
            [5, 14, 16, 4, 18, 2, 9, 10, 13, 7, 0],
            [17, 15, 8, 11, 1],
            [6, 3, 19, 12],
        ]

    def test_plain_fraction(self, provedit):
        subsets = ProvedItStrategy.split(provedit, fraction=0.8, seed=SEED, stratify_noc=False)
        assert _indices(subsets) == [
            [8, 5, 11, 3, 18, 16, 13, 2, 9, 19, 4, 12, 7, 10, 14, 6],
            [0, 17, 15, 1],
        ]

    def test_grouped_fraction(self, nfi_rnd):
        """train_test_split over lists of indices, one per mixture dataset."""
        subsets = NFIRnDStrategy.split(nfi_rnd, fraction=0.5, test_fraction=0.2, seed=SEED)
        assert _indices(subsets) == [
            [15, 16, 17, 18, 19, 20, 10, 11, 12, 13, 14],
            [3, 4, 5, 6, 7, 8, 9],
            [0, 1, 2],
        ]

    def test_stratified_k_fold(self, provedit):
        folds = ProvedItStrategy.split(provedit, k_folds=4, seed=SEED)
        assert _validation_indices(folds) == [
            [1, 3, 5, 12, 16],
            [2, 7, 8, 11, 17],
            [4, 9, 10, 15, 18],
            [0, 6, 13, 14, 19],
        ]

    def test_plain_k_fold(self, provedit):
        folds = ProvedItStrategy.split(provedit, k_folds=4, seed=SEED, stratify_noc=False)
        assert _validation_indices(folds) == [
            [0, 1, 8, 15, 17],
            [3, 5, 11, 16, 18],
            [2, 4, 9, 13, 19],
            [6, 7, 10, 12, 14],
        ]

    def test_grouped_k_fold(self, nfi_rnd):
        folds = NFIRnDStrategy.split(nfi_rnd, k_folds=3, seed=SEED)
        assert _validation_indices(folds) == [
            [0, 1, 2],
            [3, 4, 5, 15, 16, 17, 18, 19, 20],
            [6, 7, 8, 9, 10, 11, 12, 13, 14],
        ]


class TestScikitLearnSplits:
    """The same splitters without a strategy, to tell a library change from a change in ours."""

    def test_train_test_split_of_array(self):
        """As in the casework strategy, which splits an index array."""
        train, val = train_test_split(np.arange(15), train_size=0.7, random_state=7)
        assert [train.tolist(), val.tolist()] == [
            [0, 1, 14, 13, 7, 11, 3, 6, 9, 4],
            [8, 5, 10, 2, 12],
        ]

    def test_train_test_split_stratified(self):
        train, val = train_test_split(
            list(range(15)), train_size=0.6, random_state=7, stratify=[2, 3, 4] * 5
        )
        assert [train, val] == [
            [9, 6, 1, 7, 0, 4, 11, 14, 8],
            [12, 2, 3, 5, 13, 10],
        ]

    def test_k_fold(self):
        folds = KFold(n_splits=3, shuffle=True, random_state=7).split(list(range(15)))
        assert [val.tolist() for _, val in folds] == [
            [2, 5, 8, 10, 12],
            [0, 1, 7, 13, 14],
            [3, 4, 6, 9, 11],
        ]

    def test_stratified_k_fold(self):
        folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=7).split(
            list(range(15)), [2, 3, 4] * 5
        )
        assert [val.tolist() for _, val in folds] == [
            [0, 4, 7, 9, 14],
            [1, 3, 6, 8, 11],
            [2, 5, 10, 12, 13],
        ]
