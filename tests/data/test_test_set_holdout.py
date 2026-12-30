"""Tests for holding out an explicit ``test_set``, with built-in and external strategies."""

import csv
from types import SimpleNamespace
from pathlib import Path

import pytest
from torch.utils.data import Subset, Dataset, ConcatDataset

from tests.conftest import RD_DIR, HID_DIR
from tests.synthetic import TINY_RUN, SyntheticProfiles, compose_config
from dnanet.data.splitting import dataset_splitter
from dnanet.data.datamodule import DNANetDataModule
from dnanet.data.strategies import NFIRnDStrategy, ProvedItStrategy, PowerPlexFusion6CStrategy
from dnanet.data.hid_dataset import HIDDataset
from dnanet.data.peak_dataset import PeakWindowDataset


RD = NFIRnDStrategy('ground_truth')


class Files(Dataset):
    """Dataset whose items are their own file names, so that wrong indices show up."""

    def __init__(self, paths, strategy, root='/data/project') -> None:
        self.images = [SimpleNamespace(path=Path(root) / path) for path in paths]
        self.dataset_strategy = strategy
        if root is not None:
            self.root = Path(root)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index) -> str:
        return self.images[index].path.stem


def rd_files(mixtures=range(1, 7), strategy=RD, **kwargs) -> Files:
    """Two mixtures with three replicates each, for every mixture dataset."""
    return Files(
        [
            f'Raw/Mixture dataset {m}/{m}{mix}_A0{replicate}_01.hid'
            for m in mixtures
            for mix in ('A2', 'B3')
            for replicate in (1, 2, 3)
        ],
        strategy,
        **kwargs,
    )


def provedit_files() -> Files:
    return Files(
        [
            f'5 sec/{well}0{i}_RD14-0003-{donors}-1;1-M2c-0.03GF-Q{i}.0_01.5sec.hid'
            for well, donors in (('A', '31_32'), ('B', '33_34_35'))
            for i in range(1, 9)
        ],
        ProvedItStrategy(),
    )


def names(split) -> set[str]:
    return set(split)


def everything(dataset) -> set[str]:
    return {image.path.stem for image in dataset.images}


@pytest.fixture
def warnings_logged(caplog):
    caplog.set_level('WARNING')
    return lambda: [r.message for r in caplog.records if r.levelname == 'WARNING']


# -- Strategies --------------------------------------------------------------


class ReadsImages:
    """External strategy: not a DatasetStrategy, reads ``dataset.images``, strict signature."""

    calls: list[dict]

    def __init__(self) -> None:
        self.calls = []

    def split(self, dataset, fraction, val_fraction, test_fraction, seed):
        self.calls.append(
            {'val_fraction': val_fraction, 'test_fraction': test_fraction, 'seed': seed}
        )
        order = sorted(range(len(dataset.images)), key=lambda i: dataset.images[i].path.name)
        cut = round(len(order) * fraction)
        return Subset(dataset, order[:cut]), Subset(dataset, order[cut:])


@pytest.mark.parametrize(
    ('dataset', 'entry', 'options'),
    [
        (rd_files(), 'Mixture dataset 2', {'genotype_aware': True}),
        (rd_files(), 'Mixture dataset 2', {'genotype_aware': False}),
        (rd_files(), 'Mixture dataset 2', {'genotype_aware': False, 'stratify_noc': True}),
        (rd_files(), '2A2_A01_01', {'genotype_aware': True}),
        (provedit_files(), 'A02_RD14-0003-31_32-1;1-M2c-0.03GF-Q2.0_01.5sec', {}),
        (rd_files(strategy=ReadsImages()), 'Mixture dataset 2', {}),
    ],
)
def test_remainder_is_split_by_percentage(dataset, entry, options):
    train, val, test = dataset_splitter(
        dataset, test_set=[entry], val_fraction=0.2, test_fraction=0.0, seed=42, **options
    )
    expected_test = {
        image.path.stem for image in dataset.images if entry in (image.path.stem, *image.path.parts)
    }
    assert names(test) == expected_test
    assert names(train) | names(val) == everything(dataset) - expected_test
    assert not names(train) & names(val)
    # A genotype-aware split moves whole mixture datasets of six files.
    tolerance = 6 if options.get('genotype_aware') else 1
    assert len(val) == pytest.approx(0.2 * (len(dataset) - len(test)), abs=tolerance)


def test_genotype_aware_remainder_keeps_mixture_datasets_together():
    train, val, _ = dataset_splitter(
        rd_files(), test_set=['Mixture dataset 2'], val_fraction=0.2, genotype_aware=True, seed=1
    )
    assert not {name[0] for name in train} & {name[0] for name in val}


def test_strategy_receives_the_usual_options():
    """Same options with and without a test set, so strict signatures keep working."""
    strategy = ReadsImages()
    options = {'val_fraction': 0.25, 'test_fraction': 0.0, 'seed': 3}
    dataset_splitter(rd_files(strategy=strategy), **options)
    dataset_splitter(rd_files(strategy=strategy), test_set=None, **options)
    dataset_splitter(rd_files(strategy=strategy), test_set=['Mixture dataset 1'], **options)
    assert strategy.calls == [options] * 3


@pytest.mark.parametrize('empty', [None, [], [None, None]])
@pytest.mark.parametrize('options', [{'val_fraction': 0.2, 'test_fraction': 0.2}, {'k_folds': 3}])
def test_without_entries_the_split_is_unchanged(empty, options):
    def indices(splits):
        if isinstance(splits, Subset):
            return splits.indices
        return [indices(split) for split in splits] if splits else None

    options = {'test_fraction': 0.0, 'seed': 5, **options}
    assert indices(dataset_splitter(rd_files(), test_set=empty, **options)) == indices(
        dataset_splitter(rd_files(), **options)
    )


@pytest.mark.parametrize('val_fraction', [None, 0, 0.0])
def test_without_validation_everything_else_is_training_data(val_fraction):
    options = {} if val_fraction is None else {'val_fraction': val_fraction}
    dataset = rd_files()
    train, val, test = dataset_splitter(dataset, test_set=['Mixture dataset 1'], **options)
    assert val is None
    assert len(test) == 6
    assert names(train) == everything(dataset) - names(test)


def test_test_fraction_is_ignored_with_a_warning(warnings_logged):
    train, val, test = dataset_splitter(
        rd_files(), test_set='Mixture dataset 1', val_fraction=0.2, test_fraction=0.4, seed=1
    )
    assert (len(train), len(val), len(test)) == (24, 6, 6)
    assert any('test_fraction is ignored' in message for message in warnings_logged())


def test_k_folds_are_rejected():
    with pytest.raises(ValueError, match='cannot be combined with k_folds'):
        dataset_splitter(rd_files(), test_set=['Mixture dataset 1'], k_folds=3)


# -- Matching ----------------------------------------------------------------


@pytest.mark.parametrize(
    'entry',
    ['2A2_A01_01', '2A2_A01_01.hid', 'Raw/Mixture dataset 2/2A2_A01_01.hid'],
)
def test_file_entries(entry):
    _, _, test = dataset_splitter(rd_files(), test_set=[entry])
    assert names(test) == {'2A2_A01_01'}


def test_folder_path_entry():
    _, _, test = dataset_splitter(rd_files(), test_set=['Raw/Mixture dataset 2'])
    assert {name[0] for name in test} == {'2'}


@pytest.mark.parametrize('root', ['/data/project', None])
def test_only_the_path_below_the_root_counts(root):
    dataset = rd_files(root='/data/project')
    if root is None:
        del dataset.root
    for entry in ('data', 'project'):
        with pytest.raises(ValueError, match=f"match no file or folder.*'{entry}'"):
            dataset_splitter(dataset, test_set=['Mixture dataset 1', entry])


def test_every_unmatched_entry_is_named():
    with pytest.raises(ValueError, match=r"\['Mixture dataset 9', 'typo'\]"):
        dataset_splitter(rd_files(), test_set=['typo', 'Mixture dataset 1', 'Mixture dataset 9'])


def test_holding_out_everything_is_rejected():
    with pytest.raises(ValueError, match='covers the entire dataset'):
        dataset_splitter(rd_files(), test_set=['Raw'])


# -- Leakage warning -----------------------------------------------------------


@pytest.mark.parametrize(
    ('dataset', 'entries', 'group'),
    [
        # Another replicate of the same mixture stays in the training data.
        (rd_files(), ['2A2_A01_01'], 'Mixture dataset 2'),
        # All replicates are held out, but 2B3 has the same donors.
        (rd_files(), [f'2A2_A0{i}_01' for i in (1, 2, 3)], 'Mixture dataset 2'),
        (rd_files(), ['Mixture dataset 2', 'Mixture dataset 3'], None),
        (provedit_files(), ['A02_RD14-0003-31_32-1;1-M2c-0.03GF-Q2.0_01.5sec'], None),
        # Strategies without a group of their own: the same sample in another well.
        (
            Files(
                [f'{well}_RD14-0003-31_32-1_5sec.hid' for well in ('A01', 'B01', 'C01', 'D01')],
                ProvedItStrategy(),
            ),
            ['A01_RD14-0003-31_32-1_5sec'],
            'RD14-0003-31_32-1',
        ),
        (rd_files(strategy=ReadsImages()), ['2A2_A01_01'], None),
    ],
)
def test_warns_when_related_samples_are_separated(dataset, entries, group, warnings_logged):
    dataset_splitter(dataset, test_set=entries)
    messages = [message for message in warnings_logged() if 'related samples' in message]
    assert len(messages) == (group is not None)
    assert group is None or group in messages[0]


def test_failing_sample_id_does_not_prevent_the_split(warnings_logged):
    class External(ReadsImages):
        def get_sample_id(self, file_name):
            raise ValueError(file_name)

    _, _, test = dataset_splitter(rd_files(strategy=External()), test_set=['2A2_A01_01'])
    assert names(test) == {'2A2_A01_01'}


# -- ConcatDataset -------------------------------------------------------------


def test_concat_dataset():
    """Entries may match in one part only, and a part may be held out completely."""
    parts = [rd_files([1, 2, 3, 4]), provedit_files(), rd_files([5])]
    train, val, test = dataset_splitter(
        ConcatDataset(parts),
        test_set=['Mixture dataset 1', 'Mixture dataset 5'],
        val_fraction=0.25,
        seed=1,
        genotype_aware=False,
    )
    assert {name[0] for name in test} == {'1', '5'}
    assert len(test) == 12
    assert names(train) | names(val) | names(test) == set().union(*map(everything, parts))
    assert len(train) + len(val) + len(test) == sum(map(len, parts))


def test_concat_dataset_names_entries_without_any_match():
    with pytest.raises(ValueError, match=r"\['typo'\]"):
        dataset_splitter(
            ConcatDataset([rd_files([1, 2]), rd_files([3])]), test_set=['Mixture dataset 1', 'typo']
        )


# -- Real data -----------------------------------------------------------------


@pytest.fixture
def hid_dataset(tmp_path) -> HIDDataset:
    """Four mixture folders with two copies of a real HID file each, below a 'data' folder."""
    root = tmp_path / 'data' / 'rd'
    ladder = root / 'Ladder_G03_21.hid'
    stems = []
    for m in (1, 2, 3, 4):
        folder = root / f'Mixture dataset {m}'
        folder.mkdir(parents=True)
        for replicate in (1, 2):
            stems.append(f'{m}A2_A0{replicate}_01')
            (folder / f'{stems[-1]}.hid').symlink_to(HID_DIR / '1A2_A01_01.hid')
    ladder.symlink_to(HID_DIR / ladder.name)
    report = next(RD_DIR.rglob('*DTH_AlleleReport.txt'))
    (root / report.name).symlink_to(report)
    for name, header, value in (
        ('best_ladder_paths.csv', ['image_path', 'ladder_path'], ladder.name),
        ('hid_to_annotation.csv', ['Raw hid name', 'DTH name'], '1_11148_1A2'),
    ):
        with open(root / name, 'w', newline='') as f:
            csv.writer(f).writerows([header, *([stem, value] for stem in stems)])
    return HIDDataset(
        root=root,
        cache_dir=tmp_path / 'cache',
        scaling_strategy=PowerPlexFusion6CStrategy(),
        dataset_strategy=NFIRnDStrategy('DTH'),
    )


@pytest.mark.parametrize('genotype_aware', [True, False])
def test_hid_dataset_items(hid_dataset, genotype_aware):
    train, val, test = dataset_splitter(
        hid_dataset,
        test_set=['Mixture dataset 2'],
        val_fraction=0.34,
        seed=1,
        genotype_aware=genotype_aware,
    )
    found = [[image.path.stem for image in split] for split in (train, val, test)]
    assert sorted(found[2]) == ['2A2_A01_01', '2A2_A02_01']
    assert sorted(sum(found, [])) == sorted(everything(hid_dataset))
    assert all(found)
    with pytest.raises(ValueError, match="match no file or folder.*'data'"):
        dataset_splitter(hid_dataset, test_set=['data'], val_fraction=0.2)


@pytest.mark.parametrize('options', [{'val_fraction': 0.34, 'genotype_aware': True}, {}])
def test_peak_windows(hid_dataset, options):
    """The iterable PeakWindowDataset has to stay one, also without a validation split."""
    peaks = PeakWindowDataset.from_hid_dataset(hid_dataset)
    module = DNANetDataModule(
        peaks, shuffle_train=False, test_set=['Mixture dataset 2'], seed=1, **options
    )
    module.setup('fit')
    splits = [module._train_dataset, module._val_dataset, module._test_dataset]
    if not options:
        assert splits.pop(1) is None
    assert all(isinstance(split, PeakWindowDataset) for split in splits)
    files = [{image.path.stem for image in split.images} for split in splits]
    assert files[-1] == {'2A2_A01_01', '2A2_A02_01'}
    assert set().union(*files) == everything(hid_dataset)
    assert sum(map(len, files)) == len(hid_dataset)
    per_file = len(list(peaks)) // len(hid_dataset)
    assert len(list(splits[-1])) == 2 * per_file > 0


# -- Configs -------------------------------------------------------------------


FOLDER = 'Mixture dataset 1'


@pytest.mark.parametrize('splitting', ['train_val', 'train_val_test'])
@pytest.mark.parametrize(
    ('data', 'override'),
    [
        ('dnanet_rd', 'data.test_set'),
        ('provedit', 'data.test_set'),
        ('peaks_rd model=peak_classifier', 'data.test_set'),
        ('peaks_rd model=peak_classifier', 'data.hid.test_set'),
        ('concat', 'data.test_set'),
        ('concat', 'data.dataset_1.test_set'),
        ('concat', 'data.dataset_2.test_set'),
    ],
)
def test_composed_configs_hold_out_the_test_set(data, override, splitting):
    base = (f'data={data}'.split(' ')) + [f'splitting={splitting}']
    dataset = ConcatDataset([rd_files([1, 2, 3, 4]), rd_files([1, 2, 5, 6])])

    cfg = compose_config(*base, f'{override}=["{FOLDER}"]')
    _, _, test = dataset_splitter(dataset, **cfg.splitting)
    assert len(test) == 12
    assert {name[0] for name in test} == {'1'}

    _, _, test = dataset_splitter(dataset, **compose_config(*base).splitting)
    assert (test is None) == (splitting == 'train_val')


@pytest.mark.parametrize('splitting', ['train_val', 'train_val_test'])
def test_composed_config_with_a_strict_external_strategy(splitting):
    """Options of the built-in strategies are not passed on, with a test set as without."""
    strategy = ReadsImages()
    cfg = compose_config(f'splitting={splitting}', f'data.test_set=["{FOLDER}"]', 'seed=3')
    train, val, test = dataset_splitter(rd_files(strategy=strategy), **cfg.splitting)
    assert strategy.calls == [{'val_fraction': 0.2, 'test_fraction': 0.0, 'seed': 3}]
    assert (len(train), len(val), len(test)) == (24, 6, 6)


def test_external_data_config_without_the_key_keeps_working(tmp_path):
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'external.yaml').write_text('name: external\ngenotype_aware: true\n')
    cfg = compose_config(
        f'hydra.searchpath=[file://{tmp_path}]', 'data=external', 'splitting=train_val'
    )
    assert 'test_set' not in cfg.data
    train, val, test = dataset_splitter(rd_files(), **cfg.splitting)
    assert test is None
    assert len(train) + len(val) == 36


@pytest.mark.parametrize('data', ['dnanet_rd', 'concat'])
def test_cross_validation_refuses_a_test_set(data, tmp_path):
    from dnanet.tasks import cross_validate

    options = ('task=cross_validate', f'data={data}', f'output_dir={tmp_path}')
    cfg = compose_config(*options, f'data.test_set=["{FOLDER}"]')
    with pytest.raises(ValueError, match='cannot be combined with k_folds'):
        cross_validate.run(cfg, SyntheticProfiles())
    folds, _ = dataset_splitter(rd_files(), **compose_config(*options).splitting)
    assert len(folds) == 6


OTHER = 'Mixture dataset 2'


@pytest.mark.parametrize(
    ('overrides', 'expected'),
    [
        ((), FOLDER),
        # The rest was used for training, also when the splitting is overridden.
        (('splitting=train_val_test',), FOLDER),
        # Selecting the same data again does not drop the test set.
        (('data=dnanet_rd',), FOLDER),
        (('data=dnanet_rd', f'data.test_set=["{OTHER}"]'), OTHER),
        (('data=dnanet_rd', f'data.test_set=["{OTHER}"]', 'splitting=train_val'), OTHER),
    ],
)
def test_test_set_used_in_evaluation(tmp_path, overrides, expected, monkeypatch):
    tested = _train_and_evaluate(tmp_path, overrides, monkeypatch)
    assert tested == [expected] * 2


def test_dropping_the_test_set_of_the_checkpoint_warns(tmp_path, monkeypatch, warnings_logged):
    _train_and_evaluate(tmp_path, ('data=dnanet_rd', 'splitting=train_val_test'), monkeypatch)
    assert any(f"trained with test_set ['{FOLDER}']" in message for message in warnings_logged())


def _train_and_evaluate(tmp_path, overrides, monkeypatch) -> list[str]:
    """Train with FOLDER as the test set; return the folder of each evaluated sample."""
    from hydra.utils import instantiate

    from dnanet.tasks import train, evaluate

    cfg = compose_config(f'data.test_set=["{FOLDER}"]', f'output_dir={tmp_path / "a"}', *TINY_RUN)
    train.run(cfg, SyntheticProfiles(transform=instantiate(cfg.model.data_transform)))
    checkpoint = next((tmp_path / 'a' / 'checkpoints').glob('*.ckpt'))

    tested = []
    test_dataloader = DNANetDataModule.test_dataloader

    def spy(self):
        loader = test_dataloader(self)
        tested.extend(str(sample[2]['path'].parent.name) for sample in loader.dataset)
        return loader

    monkeypatch.setattr(DNANetDataModule, 'test_dataloader', spy)
    evaluate.run(
        compose_config(
            'task=evaluate',
            f'checkpoint="{checkpoint}"',
            f'output_dir={tmp_path / "b"}',
            'evaluate.num_workers=0',
            '~evaluate.callbacks',
            *overrides,
        ),
        SyntheticProfiles(),
    )
    return tested
