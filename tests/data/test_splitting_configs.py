"""The splitting configs, composed for real and run through ``dataset_splitter``.

Covers every ``conf/splitting/*.yaml`` in combination with the in-repo data
configs and with data configs and dataset strategies defined outside this
repository, which must keep splitting the way they always did.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import OmegaConf
from torch.utils.data import Subset, Dataset, ConcatDataset
from sklearn.model_selection import KFold, train_test_split

import dnanet
from dnanet.data.splitting import dataset_splitter
from dnanet.tasks.evaluate import resolve_splitting_args
from dnanet.data.peak_dataset import PeakWindowDataset
from dnanet.data.strategies.datasets import NFIRnDStrategy, ProvedItStrategy


CONF_DIR = Path(dnanet.__file__).parents[2] / 'conf'
SPLITTINGS = sorted(p.stem for p in (CONF_DIR / 'splitting').glob('*.yaml'))
SEED = 42

# An external data config, written before (or without knowledge of) the
# splitting options of the in-repo strategies.
EXTERNAL_DATA_YAML = """
name: external
dataset:
  _target_: external.Dataset
"""


def _compose(*overrides: str, searchpath: Path | None = None):
    overrides = list(overrides)
    if searchpath is not None:
        overrides.append(f'hydra.searchpath=[file://{searchpath}]')
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        return compose(config_name='config', overrides=overrides)


def _split_kwargs(cfg) -> dict:
    return OmegaConf.to_container(cfg.splitting, resolve=True) if cfg.splitting else {}


@pytest.fixture
def external_conf(tmp_path) -> Path:
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'external.yaml').write_text(EXTERNAL_DATA_YAML)
    return tmp_path


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


class _Dataset(Dataset):
    transform = None

    def __init__(self, paths: list[Path], strategy) -> None:
        self.images = [SimpleNamespace(path=p) for p in paths]
        self.dataset_strategy = strategy

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx]


# 6 mixture datasets of 10 files, 2 to 5 contributors.
RD_PATHS = [
    Path(
        f'/rd/Mixture dataset {m}/{m}{"ABCDEF"[r % 5]}{2 + r % 4}_{"ABCDEFGH"[r % 8]}{r:02d}_01.hid'
    )
    for m in range(1, 7)
    for r in range(10)
]
PROVEDIT_PATHS = [
    Path(f'/pi/A{i:02d}_RD14-0003-{"_".join(str(31 + c) for c in range(2 + i % 4))}-1;1-Q1_5sec.hid')
    for i in range(60)
]


class PercentSplitStrategy(NFIRnDStrategy):
    """External strategy accepting any option but only able to split at random."""

    received: list[dict]

    def __init__(self) -> None:
        super().__init__('DTH')
        type(self).received = []

    @classmethod
    def _split(cls, dataset, fraction=None, seed=None, k_folds=None, test_fraction=0.0, **kwargs):
        cls.received.append(kwargs)
        return _percent_split(dataset, fraction, seed, k_folds, test_fraction)


class StrictPercentSplitStrategy(NFIRnDStrategy):
    """External strategy whose ``_split`` only names the options it needs."""

    def __init__(self) -> None:
        super().__init__('DTH')

    @classmethod
    def _split(
        cls, dataset, fraction=None, seed=None, k_folds=None, val_fraction=0.0, test_fraction=0.0
    ):
        return _percent_split(dataset, fraction, seed, k_folds, test_fraction)


def _percent_split(dataset, fraction, seed, k_folds, test_fraction):
    return [
        Subset(dataset, idx)
        if not isinstance(idx, tuple)
        else tuple(Subset(dataset, i) for i in idx)
        for idx in _random_indices(len(dataset), fraction, seed, k_folds, test_fraction)
    ]


def _random_indices(n, fraction=None, seed=SEED, k_folds=None, test_fraction=0.0):
    """The plain random split, spelled out independently of the code under test."""
    indices = list(range(n))
    if k_folds is not None:
        folds = KFold(n_splits=k_folds, shuffle=True, random_state=seed).split(indices)
        return [(train.tolist(), val.tolist()) for train, val in folds]
    if test_fraction:
        main, test = train_test_split(indices, train_size=1.0 - test_fraction, random_state=seed)
        train, val = train_test_split(
            main, train_size=fraction / (1.0 - test_fraction), random_state=seed
        )
        return [train, val, test]
    return train_test_split(indices, train_size=fraction, random_state=seed)


def _expected_random(splitting: str, n: int = 60):
    return {
        'train_val': lambda: _random_indices(n, fraction=0.8),
        'train_val_test': lambda: _random_indices(n, fraction=1.0 - 0.2 - 0.2, test_fraction=0.2),
        'cross_validate': lambda: _random_indices(n, k_folds=6),
    }[splitting]()


def _paths(dataset) -> list[Path]:
    if isinstance(dataset, ConcatDataset):
        return [p for part in dataset.datasets for p in _paths(part)]
    if isinstance(dataset, Subset):
        return [dataset.dataset.images[i].path for i in dataset.indices]
    return [img.path for img in dataset.images]


def _groups(splitting: str, result) -> list[list[list[Path]]]:
    """Normalise a splitter result to a list of folds, each a list of path lists."""
    if splitting == 'cross_validate':
        folds, test = result
        assert test is None
        return [[_paths(train), _paths(val)] for train, val in folds]
    return [[_paths(part) for part in result if part is not None]]


def _run(cfg, splitting: str, dataset):
    return _groups(splitting, dataset_splitter(dataset, **_split_kwargs(cfg)))


def _mixtures(paths: list[Path]) -> set[str]:
    return {m.group() for p in paths if (m := re.search(r'Mixture dataset \d', str(p)))}


def _assert_partition(splitting: str, folds, all_paths: list[Path]) -> None:
    n = len(all_paths)
    fractions = {
        'train_val': [0.8, 0.2],
        'train_val_test': [0.6, 0.2, 0.2],
        'cross_validate': [5 / 6, 1 / 6],
    }[splitting]
    assert len(folds) == (6 if splitting == 'cross_validate' else 1)
    for parts in folds:
        assert len(parts) == len(fractions)
        assert sorted(p for part in parts for p in part) == sorted(all_paths)
        for part, fraction in zip(parts, fractions, strict=True):
            # A genotype-aware split moves whole mixture datasets (1/6 each).
            assert abs(len(part) / n - fraction) <= 1 / 6
    if splitting == 'cross_validate':
        assert sorted(p for _, val in folds for p in val) == sorted(all_paths)


SPLITTING_CONFIGS = [s for s in SPLITTINGS if s != 'none']


def test_every_splitting_config_is_covered():
    assert SPLITTINGS == ['cross_validate', 'none', 'train_val', 'train_val_test']


# ---------------------------------------------------------------------------
# In-repo data configs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('splitting', SPLITTING_CONFIGS)
class TestInRepoDataConfigs:
    def test_dnanet_rd_never_shares_donors(self, splitting):
        cfg = _compose('data=dnanet_rd', f'splitting={splitting}')
        folds = _run(cfg, splitting, _Dataset(RD_PATHS, NFIRnDStrategy('DTH')))

        _assert_partition(splitting, folds, RD_PATHS)
        for parts in folds:
            assert sum(len(_mixtures(part)) for part in parts) == 6

    def test_peaks_rd_never_shares_donors(self, splitting):
        cfg = _compose('data=peaks_rd', 'model=peak_classifier', f'splitting={splitting}')
        strategy = NFIRnDStrategy('DTH')
        dataset = PeakWindowDataset(strategy, images=_Dataset(RD_PATHS, strategy).images)
        folds = _run(cfg, splitting, dataset)

        _assert_partition(splitting, folds, RD_PATHS)
        for parts in folds:
            assert sum(len(_mixtures(part)) for part in parts) == 6

    def test_provedit_splits_as_before_the_options_were_forwarded(self, splitting):
        """Existing ProvedIt checkpoints rely on these splits when they are evaluated.

        ``train_val`` always passed the (falsy) option, the other configs left
        it to the strategy, which balances the number of contributors.
        """
        cfg = _compose('data=provedit', f'splitting={splitting}')
        dataset = _Dataset(PROVEDIT_PATHS, ProvedItStrategy())
        shape = {
            'train_val': {'val_fraction': 0.2, 'test_fraction': 0.0, 'stratify_noc': False},
            'train_val_test': {'val_fraction': 0.2, 'test_fraction': 0.2},
            'cross_validate': {'k_folds': 6, 'test_fraction': 0.0},
        }[splitting]
        expected = _groups(splitting, dataset_splitter(dataset, seed=SEED, **shape))

        assert _run(cfg, splitting, dataset) == expected

    def test_provedit_without_stratification_is_a_random_split(self, splitting):
        cfg = _compose('data=provedit', f'splitting={splitting}', 'data.stratify_noc=false')
        dataset = _Dataset(PROVEDIT_PATHS, ProvedItStrategy())
        folds = _run(cfg, splitting, dataset)

        expected = _expected_random(splitting)
        if splitting != 'cross_validate':
            expected = [tuple(expected)]
        assert folds == [[[PROVEDIT_PATHS[i] for i in idx] for idx in parts] for parts in expected]

    @pytest.mark.parametrize(
        'other',
        [
            (PROVEDIT_PATHS, ProvedItStrategy),
            (PROVEDIT_PATHS, PercentSplitStrategy),
            (PROVEDIT_PATHS, StrictPercentSplitStrategy),
        ],
        ids=['provedit', 'external', 'external-strict'],
    )
    def test_concat_never_shares_rd_donors(self, splitting, other):
        cfg = _compose('data=concat', f'splitting={splitting}')
        paths, strategy = other
        dataset = ConcatDataset(
            [_Dataset(paths, strategy()), _Dataset(RD_PATHS, NFIRnDStrategy('DTH'))]
        )
        folds = _run(cfg, splitting, dataset)

        _assert_partition(splitting, folds, paths + RD_PATHS)
        for parts in folds:
            assert sum(len(_mixtures(part)) for part in parts) == 6
        # The other dataset is still split by percentage on its own.
        sizes = {
            'train_val': [48, 12],
            'train_val_test': [36, 12, 12],
            'cross_validate': [50, 10],
        }[splitting]
        for parts in folds:
            assert [sum(p in PROVEDIT_PATHS for p in part) for part in parts] == sizes


@pytest.mark.parametrize('data', ['dnanet_rd', 'provedit', 'concat'])
def test_none_config_uses_the_entire_dataset(data):
    dataset = _Dataset(RD_PATHS, NFIRnDStrategy('DTH'))
    cfg = _compose(f'data={data}', 'splitting=none')
    assert dataset_splitter(dataset, **_split_kwargs(cfg)) == (dataset, None, None)


@pytest.mark.parametrize('splitting', SPLITTING_CONFIGS)
def test_explicit_opt_out_is_honoured(splitting):
    cfg = _compose('data=dnanet_rd', 'data.genotype_aware=false', f'splitting={splitting}')
    folds = _run(cfg, splitting, _Dataset(RD_PATHS, NFIRnDStrategy('DTH')))

    assert len(_mixtures(folds[0][0]) & _mixtures(folds[0][1])) > 0


# ---------------------------------------------------------------------------
# External data configs and strategies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('splitting', SPLITTING_CONFIGS)
class TestExternalDataConfig:
    @pytest.mark.parametrize('strategy', [PercentSplitStrategy, StrictPercentSplitStrategy])
    def test_external_strategy_keeps_its_percent_split(self, external_conf, splitting, strategy):
        cfg = _compose('data=external', f'splitting={splitting}', searchpath=external_conf)
        folds = _run(cfg, splitting, _Dataset(RD_PATHS, strategy()))

        expected = _expected_random(splitting)
        if splitting != 'cross_validate':
            expected = [tuple(expected)]
        assert folds == [[[RD_PATHS[i] for i in idx] for idx in parts] for parts in expected]

    def test_only_train_val_passes_unset_options(self, external_conf, splitting):
        """train_val has always passed ``None``; the others never passed the options."""
        cfg = _compose('data=external', f'splitting={splitting}', searchpath=external_conf)
        dataset_splitter(_Dataset(RD_PATHS, PercentSplitStrategy()), **_split_kwargs(cfg))

        (received,) = PercentSplitStrategy.received
        received = {k: v for k, v in received.items() if k != 'val_fraction'}
        unset = {'stratify_noc': None, 'genotype_aware': None}
        assert received == (unset if splitting == 'train_val' else {})

    @pytest.mark.parametrize('data', ['external', 'peaks_rd', 'concat'])
    def test_genotype_aware_default_of_a_strategy(self, external_conf, splitting, data):
        """Without the key, train_val is a percent split and the others use the default.

        Holds as well when the config is wrapped by ``peaks_rd`` or ``concat``.
        """
        wrap = {
            'external': [],
            'peaks_rd': ['data@data.hid=external', 'model=peak_classifier'],
            'concat': ['data@data.dataset_1=external', 'data@data.dataset_2=external'],
        }[data]
        cfg = _compose(f'data={data}', *wrap, f'splitting={splitting}', searchpath=external_conf)
        folds = _run(cfg, splitting, _Dataset(RD_PATHS, NFIRnDStrategy('DTH')))

        if splitting == 'train_val':
            expected = _expected_random(splitting)
            assert folds == [[[RD_PATHS[i] for i in idx] for idx in expected]]
        else:
            for parts in folds:
                assert sum(len(_mixtures(part)) for part in parts) == 6


def test_unsupported_option_is_reported():
    messages: list[str] = []
    sink = logger.add(messages.append, level='WARNING')
    try:
        dataset_splitter(
            _Dataset(RD_PATHS, StrictPercentSplitStrategy()),
            val_fraction=0.2,
            seed=SEED,
            stratify_noc=False,
            genotype_aware=True,
        )
    finally:
        logger.remove(sink)
    assert any('does not support `genotype_aware`' in m for m in messages)
    assert not any('stratify_noc' in m for m in messages)


# ---------------------------------------------------------------------------
# Evaluating checkpoints
# ---------------------------------------------------------------------------


class TestEvaluateCheckpoint:
    def _evaluate(self, checkpoint_splitting: dict, *overrides: str, **kwargs):
        checkpoint_cfg = OmegaConf.create({'splitting': checkpoint_splitting})
        cfg = _compose('task=evaluate', *overrides, **kwargs)
        args = resolve_splitting_args(cfg, checkpoint_cfg)
        return dataset_splitter(_Dataset(RD_PATHS, NFIRnDStrategy('DTH')), **args)

    def test_saved_null_stays_the_old_random_split(self):
        """Older default runs saved ``genotype_aware: null`` and split at random."""
        train, val, _ = self._evaluate(
            {
                'val_fraction': 0.2,
                'test_fraction': 0.0,
                'seed': SEED,
                'stratify_noc': False,
                'genotype_aware': None,
            }
        )
        assert [train.indices, val.indices] == _random_indices(60, fraction=0.8)

    def test_splitting_override_without_data_uses_strategy_default(self):
        """The evaluate task has no data config, so there is no key to read."""
        parts = self._evaluate({'val_fraction': 0.2}, 'splitting=train_val_test')
        assert sum(len(_mixtures(_paths(part))) for part in parts) == 6

    @pytest.mark.parametrize('genotype_aware', [True, False])
    @pytest.mark.parametrize(
        'overrides',
        [['splitting=train_val_test'], ['splitting=train_val', 'splitting.test_fraction=0.2']],
        ids=['train_val_test', 'train_val'],
    )
    def test_splitting_override_never_tests_on_training_files(self, overrides, genotype_aware):
        options = {'seed': SEED, 'stratify_noc': False, 'genotype_aware': genotype_aware}
        trained_on, _, _ = dataset_splitter(
            _Dataset(RD_PATHS, NFIRnDStrategy('DTH')), val_fraction=0.2, **options
        )
        _, _, test = self._evaluate({'val_fraction': 0.2, **options}, *overrides)
        assert set(_paths(test)).isdisjoint(_paths(trained_on))

    def test_provided_data_config_wins_over_checkpoint(self, external_conf):
        parts = self._evaluate(
            {'val_fraction': 0.2, 'genotype_aware': False},
            'data=external',
            'splitting=train_val_test',
            searchpath=external_conf,
        )
        assert sum(len(_mixtures(_paths(part))) for part in parts) == 6

    def test_explicit_option_wins_over_checkpoint(self):
        args = resolve_splitting_args(
            _compose('task=evaluate', 'splitting=train_val_test', 'splitting.genotype_aware=false'),
            OmegaConf.create({'splitting': {'genotype_aware': True}}),
        )
        assert args['genotype_aware'] is False


# ---------------------------------------------------------------------------
# Genotype-aware split: indices and logging
# ---------------------------------------------------------------------------


def _index_groups() -> list[list[int]]:
    return [list(range(10 * m, 10 * m + 10)) for m in range(6)]


class TestGenotypeAwareSplit:
    @pytest.mark.parametrize('seed', range(5))
    def test_indices_match_splitting_the_groups_themselves(self, seed):
        """The same seed must keep giving the same split."""
        dataset = _Dataset(RD_PATHS, NFIRnDStrategy('DTH'))
        train, val, _ = dataset_splitter(dataset, val_fraction=0.2, seed=seed, genotype_aware=True)
        expected = train_test_split(_index_groups(), train_size=0.8, random_state=seed)
        assert [train.indices, val.indices] == [sum(groups, []) for groups in expected]

    @pytest.mark.parametrize('seed', range(5))
    def test_three_way_indices_match_splitting_the_groups_themselves(self, seed):
        dataset = _Dataset(RD_PATHS, NFIRnDStrategy('DTH'))
        parts = dataset_splitter(
            dataset, val_fraction=0.2, test_fraction=0.2, seed=seed, genotype_aware=True
        )
        main, test = train_test_split(_index_groups(), train_size=0.8, random_state=seed)
        train, val = train_test_split(main, train_size=(1.0 - 0.2 - 0.2) / 0.8, random_state=seed)
        assert [p.indices for p in parts] == [sum(groups, []) for groups in (train, val, test)]

    @pytest.mark.parametrize('test_fraction', [0.0, 0.2])
    def test_log_names_the_mixture_datasets_of_each_split(self, test_fraction):
        messages: list[str] = []
        sink = logger.add(messages.append, level='INFO')
        try:
            parts = dataset_splitter(
                _Dataset(RD_PATHS, NFIRnDStrategy('DTH')),
                val_fraction=0.2,
                test_fraction=test_fraction,
                seed=SEED,
                genotype_aware=True,
            )
        finally:
            logger.remove(sink)
        log = ''.join(messages)
        for name, part in zip(('train', 'val', 'test'), parts, strict=True):
            if part is not None:
                assert f'{name}: {sorted(_mixtures(_paths(part)))}' in log
