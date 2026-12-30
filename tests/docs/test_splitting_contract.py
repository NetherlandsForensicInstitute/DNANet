"""Runs the example ``_split`` from docs/guides/datasets.md through the real splitting code."""

from __future__ import annotations

import re
from types import SimpleNamespace
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from dnanet.data.splitting import dataset_splitter
from dnanet.data.strategies.datasets.dataset import DatasetStrategy


WORKSPACE = Path(__file__).parents[2]
N_PROFILES = 40


@pytest.fixture
def documented_strategy() -> type[DatasetStrategy]:
    """An external strategy whose ``_split`` is the code block shown in the guide."""
    guide = (WORKSPACE / 'docs/guides/datasets.md').read_text(encoding='utf-8')
    blocks = re.findall(r'^```python\n(.*?)^```', guide, flags=re.MULTILINE | re.DOTALL)
    (example,) = [block for block in blocks if 'def _split' in block]

    namespace: dict = {}
    exec(example, namespace)
    return type('DocumentedStrategy', (DatasetStrategy,), {'_split': namespace['_split']})


class ProfileDataset(Dataset):
    def __init__(self, strategy) -> None:
        self.dataset_strategy = strategy
        self.images = [SimpleNamespace(path=Path(f'{i}.hid')) for i in range(N_PROFILES)]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> int:
        return index


def _split(strategy, *overrides: str):
    """Split with the arguments a real run gets from conf/splitting."""
    with initialize_config_dir(config_dir=str(WORKSPACE / 'conf'), version_base=None):
        cfg = compose(config_name='config', overrides=['data=provedit', *overrides])
    kwargs = OmegaConf.to_container(cfg.splitting, resolve=True)
    return dataset_splitter(ProfileDataset(strategy), **kwargs)


def _assert_partition(*parts, total=range(N_PROFILES)) -> None:
    assert sorted(i for part in parts for i in part) == sorted(total)


def test_train_val(documented_strategy):
    train, val, test = _split(documented_strategy, 'splitting=train_val')
    assert (len(train), len(val), test) == (32, 8, None)
    _assert_partition(train, val)


def test_train_val_test(documented_strategy):
    parts = _split(documented_strategy, 'splitting=train_val_test')
    assert [len(part) for part in parts] == [24, 8, 8]
    _assert_partition(*parts)


@pytest.mark.parametrize(('test_fraction', 'n_test'), [(0.0, 0), (0.25, 10)])
def test_k_fold(documented_strategy, test_fraction, n_test):
    folds, test = _split(
        documented_strategy, 'splitting=cross_validate', f'splitting.test_fraction={test_fraction}'
    )
    held_out = list(test) if test is not None else []
    assert len(held_out) == n_test
    assert len(folds) == 6
    remaining = set(range(N_PROFILES)) - set(held_out)
    for train, val in folds:
        _assert_partition(train, val, total=remaining)
    _assert_partition(*[val for _, val in folds], total=remaining)


def test_same_seed_gives_same_split(documented_strategy):
    first, second = (_split(documented_strategy, 'splitting=train_val_test') for _ in range(2))
    assert [list(part) for part in first] == [list(part) for part in second]
