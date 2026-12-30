from __future__ import annotations

import os
import inspect
from typing import TYPE_CHECKING, Any, cast
from pathlib import Path
from functools import cached_property

from loguru import logger
from torch.utils.data import Subset, Dataset, ConcatDataset, IterableDataset

from dnanet.data.dataset import TransformableDataset


if TYPE_CHECKING:
    from dnanet.data.image import HIDImage
    from dnanet.data.strategies.datasets.dataset import DatasetStrategy


AnyDataset = Dataset | TransformableDataset

FractionalSplitResult = tuple[Dataset, Dataset | None, Dataset | None]
KFoldSplitResult = tuple[list[tuple[Dataset, Dataset]], Dataset | None]


# Value a splitting config uses for "the data config does not set this option".
# ``None`` cannot serve that purpose: it is a real (falsy) value in the configs
# saved with existing checkpoints, whose splits must stay reproducible.
STRATEGY_DEFAULT = 'strategy_default'

# Options that are only meaningful to strategies that know about them.
STRATEGY_OPTIONS = ('stratify_noc', 'genotype_aware')


def _supported_by(strategy: DatasetStrategy, split_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop the strategy options that the strategy's ``_split`` does not accept.

    The splitting configs offer the same options to every strategy, including
    each part of a ConcatDataset. A strategy without such an option keeps
    splitting the way it always does.
    """
    parameters = inspect.signature(getattr(strategy, '_split', strategy.split)).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return split_kwargs

    unsupported = [k for k in STRATEGY_OPTIONS if k in split_kwargs and k not in parameters]
    for option in unsupported:
        if split_kwargs[option]:
            logger.warning(f'{type(strategy).__name__} does not support `{option}`, ignoring it')
    return {k: v for k, v in split_kwargs.items() if k not in unsupported}


def dataset_splitter(dataset: AnyDataset, **split_kwargs: Any) -> FractionalSplitResult:
    """Dispatch splitting to the right helper based on kwargs.

    Fractional split (val_fraction required):
        Returns (train, val, test) — test is None when test_fraction is 0.
    K-Fold split (k_folds required, val_fraction must be absent):
        Returns (folds, test) where folds is a list of (train, val) pairs.
    No kwargs:
        Returns (dataset, None, None).

    Options equal to ``STRATEGY_DEFAULT`` are not passed to the strategy.

    ``test_set`` names files or folders to hold out as the test set. The
    remaining samples are split as usual, without ``test_fraction``; see
    :func:`_hold_out_test_set`. It cannot be combined with ``k_folds``.
    """
    split_kwargs = {k: v for k, v in split_kwargs.items() if v != STRATEGY_DEFAULT}
    test_set = flatten_test_set(split_kwargs.pop('test_set', None))
    if test_set:
        return _split_around_test_set(dataset, test_set, **split_kwargs)

    val_fraction = split_kwargs.get('val_fraction')
    k_folds = split_kwargs.get('k_folds')

    # Normalize missing test_fraction to 0.0 for fractional splits
    if 'test_fraction' not in split_kwargs and val_fraction is not None:
        split_kwargs = {**split_kwargs, 'test_fraction': 0.0}
    test_fraction = split_kwargs.get('test_fraction')

    if val_fraction is None and test_fraction is None and k_folds is None:
        return cast('Dataset', dataset), None, None  # type: ignore[return-value]

    match (val_fraction, test_fraction, k_folds):
        # Catch unexpected splitting arguments
        case (float(), float(), None) if val_fraction + test_fraction >= 1.0:
            raise ValueError(
                f'val_fraction ({val_fraction}) + test_fraction ({test_fraction}) must be < 1.0'
            )
        case (float(), _, _) if val_fraction < 0.0:
            raise ValueError(f'val_fraction must be > 0, got {val_fraction}')
        case (_, float(), _) if test_fraction < 0.0:
            raise ValueError(f'test_fraction must be >= 0, got {test_fraction}')
        # Fractional splitting
        case (float(), float(), None) if isinstance(dataset, ConcatDataset):
            return _apply_concatenated_dataset_splitting(dataset, **split_kwargs)
        case (float(), float(), None):
            return _apply_single_dataset_splitting(dataset, **split_kwargs)
        # K-fold splitting
        case (None, float(), int()) if isinstance(dataset, ConcatDataset):
            return _apply_concatenated_dataset_kfold_splitting(dataset, **split_kwargs)  # type: ignore[return-value]
        case (None, float(), int()):
            return _apply_single_dataset_kfold_splitting(dataset, **split_kwargs)  # type: ignore[return-value]
        case _:
            raise ValueError(
                f'Unrecognised split_kwargs combination: {split_kwargs}. '
                'Provide val_fraction for fractional splits or k_folds (without val_fraction) for k-fold.'
            )


class _HoldoutRemainder(Subset):
    """The samples that remain after holding out a test set, still splittable.

    Strategies are written against datasets, so besides being a ``Subset`` this
    offers the per-sample accessors that strategies read. All of them use the
    positions within the remainder.
    """

    @cached_property
    def images(self) -> list[HIDImage]:
        images = self.dataset.images  # type: ignore[attr-defined]
        return [images[i] for i in self.indices]

    @property
    def dataset_strategy(self) -> DatasetStrategy:
        return self.dataset.dataset_strategy  # type: ignore[attr-defined]

    @property
    def transform(self) -> Any:
        return getattr(self.dataset, 'transform', None)

    def get_image(self, index: int) -> HIDImage:
        return self.dataset.get_image(self.indices[index])  # type: ignore[attr-defined]

    def get_stub_image(self, index: int) -> HIDImage:
        return self.images[index]


def flatten_test_set(test_set: Any) -> list[str]:
    """Return the entries of a test_set option as a flat list; ``None`` means no entries.

    Nested lists occur when a config combines the test sets of several datasets.
    """
    if test_set is None:
        return []
    if isinstance(test_set, (str, int)):
        return [str(test_set)]
    return [entry for item in test_set for entry in flatten_test_set(item)]


def _split_around_test_set(
    dataset: AnyDataset, test_set: list[str], **split_kwargs: Any
) -> FractionalSplitResult:
    """Hold out ``test_set`` and split the remaining samples like any other dataset."""
    if split_kwargs.get('k_folds') is not None:
        raise ValueError(
            'test_set cannot be combined with k_folds splitting. '
            'Set data.test_set=null to cross-validate on all samples.'
        )
    if split_kwargs.pop('test_fraction', None):
        logger.warning('test_fraction is ignored, because test_set defines the test set')

    remainder, test = _hold_out_test_set(dataset, test_set)
    if split_kwargs.get('val_fraction') is not None:
        # Accept 0, for training on everything that is not held out.
        split_kwargs['val_fraction'] = float(split_kwargs['val_fraction'])
    train, val, _ = dataset_splitter(remainder, **split_kwargs)
    return train, val, test


def _hold_out_test_set(dataset: AnyDataset, test_set: list[str]) -> tuple[AnyDataset, Dataset]:
    """Partition a dataset into (remainder, test).

    An entry selects the files whose name (with or without extension) it equals,
    or all files in the folder it names. Only the path below the dataset root
    counts. In a ConcatDataset, entries apply to every sub-dataset.

    Raises:
        ValueError: If an entry matches nothing, or nothing remains to train on.
    """
    parts = dataset.datasets if isinstance(dataset, ConcatDataset) else [dataset]
    remainders: list[Any] = []
    held_out: list[Any] = []
    unmatched = set(test_set)
    for part in parts:
        rest_idx: list[int] = []
        test_idx: list[int] = []
        for i, names in enumerate(_selectable_names(part)):
            matches = names.intersection(test_set)
            unmatched -= matches
            (test_idx if matches else rest_idx).append(i)
        if not test_idx:
            remainders.append(part)
            continue
        held_out.append(_select(part, test_idx, Subset))
        if rest_idx:
            remainders.append(_select(part, rest_idx, _HoldoutRemainder))
            _warn_about_shared_samples(part, test_idx, rest_idx)

    if unmatched:
        raise ValueError(
            f'test_set entries match no file or folder in the dataset: {sorted(unmatched)}'
        )
    if not remainders:
        raise ValueError('test_set covers the entire dataset; nothing left to train on')

    if isinstance(dataset, ConcatDataset):
        return ConcatDataset(remainders), ConcatDataset(held_out)
    return remainders[0], held_out[0]


def _select(dataset: Any, indices: list[int], subset_class: type[Subset]) -> Any:
    """Select samples, with the dataset's own ``subset`` when it is not indexable."""
    if isinstance(dataset, IterableDataset):
        return dataset.subset(indices)  # type: ignore[attr-defined]
    return subset_class(dataset, indices)


def _selectable_names(dataset: Any) -> list[set[str]]:
    """Return, per sample, the test_set entries that would select it."""
    if not hasattr(dataset, 'images'):
        raise ValueError(f'test_set requires a dataset with .images, got {type(dataset).__name__}')
    paths = [Path(image.path).absolute() for image in dataset.images]
    root = _dataset_root(dataset)
    if root is None or not all(path.is_relative_to(root) for path in paths):
        # Unknown root: at least leave out the folders that all samples share.
        root = Path(os.path.commonpath([path.parent for path in paths]))

    names = []
    for path in paths:
        relative = path.relative_to(root)
        folders = relative.parents[:-1]  # without '.', the root itself
        names.append(
            {relative.stem, relative.name, relative.as_posix()}
            | {folder.name for folder in folders}
            | {folder.as_posix() for folder in folders}
        )
    return names


def _dataset_root(dataset: Any) -> Path | None:
    root = getattr(dataset, 'root', None)
    if root is None:
        # PeakWindowDataset wraps the dataset that has the root.
        root = getattr(getattr(dataset, '_base_dataset', None), 'root', None)
    return None if root is None else Path(root).absolute()


def _warn_about_shared_samples(dataset: Any, test_idx: list[int], rest_idx: list[int]) -> None:
    """Warn when a sample group ends up in the test set as well as in the rest."""
    strategy = dataset.dataset_strategy
    # Strategies that do not derive from DatasetStrategy only have a sample ID.
    group_of = getattr(strategy, 'get_leakage_group', None) or getattr(
        strategy, 'get_sample_id', None
    )
    if group_of is None:
        return
    images = dataset.images
    try:
        test_groups, rest_groups = (
            {group_of(Path(images[i].path).name) for i in indices} - {None}
            for indices in (test_idx, rest_idx)
        )
    except Exception as error:  # noqa: BLE001 - a failing check must not prevent the split
        logger.debug('Could not check the test_set for shared samples: {}', error)
        return
    if shared := sorted(map(str, test_groups & rest_groups)):
        logger.warning(
            'test_set holds out only part of {} group(s) of related samples; the rest is used for '
            'training/validation, so test results may be too optimistic. Hold out whole groups '
            'to avoid this: {}{}',
            len(shared),
            ', '.join(shared[:10]),
            ', ...' if len(shared) > 10 else '',
        )


def _apply_single_dataset_splitting(
    dataset: AnyDataset, **split_kwargs: Any
) -> tuple[Subset, Subset | None, Subset | None]:
    """Apply fractional splitting for a single dataset using its strategy."""
    val_fraction: float = split_kwargs.get('val_fraction', 0.0)
    test_fraction: float = split_kwargs.get('test_fraction', 0.0)
    train_fraction = 1.0 - val_fraction - test_fraction

    strategy: DatasetStrategy = dataset.dataset_strategy  # type: ignore[union-attr]
    split_kwargs = _supported_by(strategy, split_kwargs)

    val_data: Subset | None = None
    test_data: Subset | None = None

    if test_fraction > 0.0:
        train_data, val_data, test_data = cast(
            'tuple[Subset, Subset, Subset]',
            strategy.split(dataset, fraction=train_fraction, **split_kwargs),
        )
    elif val_fraction > 0.0:
        train_data, val_data = cast(
            'tuple[Subset, Subset]',
            strategy.split(dataset, fraction=train_fraction, **split_kwargs),
        )
    else:
        train_data = cast('Subset', dataset)

    return train_data, val_data, test_data


def _apply_concatenated_dataset_splitting(
    dataset: ConcatDataset, **split_kwargs: Any
) -> tuple[ConcatDataset, ConcatDataset | None, ConcatDataset | None]:
    """Split each sub-dataset independently and recombine."""
    subsets_train: list[Dataset] = []
    subsets_val: list[Dataset] = []
    subsets_test: list[Dataset] = []

    for ds in dataset.datasets:
        train_data, val_data, test_data = _apply_single_dataset_splitting(ds, **split_kwargs)
        subsets_train.append(train_data)
        if val_data is not None:
            subsets_val.append(val_data)
        if test_data is not None:
            subsets_test.append(test_data)

    train = ConcatDataset(subsets_train)
    val: ConcatDataset | None = ConcatDataset(subsets_val) if subsets_val else None
    test: ConcatDataset | None = ConcatDataset(subsets_test) if subsets_test else None
    return train, val, test


def _apply_single_dataset_kfold_splitting(
    dataset: AnyDataset, **split_kwargs: Any
) -> KFoldSplitResult:
    split_parameters = dict(split_kwargs)
    k_folds: int = split_parameters.pop('k_folds')
    test_fraction: float | None = split_parameters.pop('test_fraction', None)

    strategy: DatasetStrategy = dataset.dataset_strategy  # type: ignore[union-attr]
    split_parameters = _supported_by(strategy, split_parameters)

    if test_fraction:
        # Split off test set first, then k-fold the remainder
        k_fold_set, test_set = cast(
            'tuple[Subset, Subset]',
            strategy.split(dataset=dataset, fraction=1.0 - test_fraction, **split_parameters),
        )
        folds = cast(
            'list[tuple[Dataset, Dataset]]',
            strategy.split(dataset=k_fold_set, k_folds=k_folds, **split_parameters),
        )
        return folds, test_set

    folds = cast(
        'list[tuple[Dataset, Dataset]]',
        strategy.split(dataset=dataset, k_folds=k_folds, **split_parameters),
    )
    return folds, None


def _apply_concatenated_dataset_kfold_splitting(
    dataset: ConcatDataset, **split_kwargs: Any
) -> KFoldSplitResult:
    test_subsets: list[Dataset] = []
    k_folds: int = split_kwargs['k_folds']
    fold_groups: list[list[tuple[Dataset, Dataset]]] = [[] for _ in range(k_folds)]

    for ds in dataset.datasets:
        folds, test_set = _apply_single_dataset_kfold_splitting(ds, **split_kwargs)
        for idx, fold in enumerate(folds):
            fold_groups[idx].append(fold)
        if test_set is not None:
            test_subsets.append(test_set)

    fold_datasets: list[tuple[Dataset, Dataset]] = [
        (ConcatDataset([t for t, _ in group]), ConcatDataset([v for _, v in group]))
        for group in fold_groups
    ]
    return fold_datasets, ConcatDataset(test_subsets) if test_subsets else None
