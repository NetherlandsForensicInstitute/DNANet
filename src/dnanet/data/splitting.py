from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast
from pathlib import Path

from loguru import logger
from torch.utils.data import Subset, Dataset, ConcatDataset

from dnanet.data.dataset import TransformableDataset


if TYPE_CHECKING:
    from dnanet.data.strategies.datasets.dataset import DatasetStrategy


AnyDataset = Dataset | TransformableDataset

FractionalSplitResult = tuple[Dataset, Dataset | None, Dataset | None]
KFoldSplitResult = tuple[list[tuple[Dataset, Dataset]], Dataset | None]


def dataset_splitter(dataset: AnyDataset, **split_kwargs: Any) -> FractionalSplitResult:
    """Dispatch splitting to the right helper based on kwargs.

    Fractional split (val_fraction required):
        Returns (train, val, test) — test is None when test_fraction is 0.
    K-Fold split (k_folds required, val_fraction must be absent):
        Returns (folds, test) where folds is a list of (train, val) pairs.
    No kwargs:
        Returns (dataset, None, None).

    ``test_set`` (a list of file stems or folder names, e.g. mixture dataset
    folders) carves out an explicit, config-reviewed test set before the
    fractional split; see :func:`_apply_test_set_splitting`.
    """
    test_set = split_kwargs.pop('test_set', None)
    if test_set:
        if split_kwargs.get('k_folds') is not None:
            raise ValueError('test_set cannot be combined with k_folds splitting')
        if split_kwargs.get('test_fraction'):
            logger.warning(
                'test_set given: ignoring test_fraction={} — the explicit holdout is the test set',
                split_kwargs['test_fraction'],
            )
        return _apply_test_set_splitting(dataset, list(test_set), **split_kwargs)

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


def _match_test_set_indices(dataset: AnyDataset, test_set: list[str]) -> tuple[list[int], list[int]]:
    """Partition dataset indices into (holdout, rest) by stem/folder match.

    An entry matches a sample when it equals the file stem or any parent
    folder name (e.g. a mixture dataset folder).
    """
    images = getattr(dataset, 'images', None)
    if images is None:
        raise ValueError(
            'test_set requires a dataset exposing .images (e.g. HIDDataset), '
            f'got {type(dataset).__name__}'
        )

    wanted = set(test_set)
    holdout: list[int] = []
    rest: list[int] = []
    for i, image in enumerate(images):
        path = Path(image.path.absolute())
        if path.stem in wanted or any(part in wanted for part in path.parts):
            holdout.append(i)
        else:
            rest.append(i)
    return holdout, rest


def _apply_test_set_splitting(
    dataset: AnyDataset, test_set: list[str], **split_kwargs: Any
) -> FractionalSplitResult:
    """Hold out an explicit test set, then split the remainder fractionally.

    Makes the held-out test set a reviewed config fact instead of a
    seed-dependent random draw. ``test_fraction`` is ignored (with a
    warning) when ``test_set`` is given; k-fold splitting is incompatible.
    Both guards live in :func:`dataset_splitter` so the concat path warns too.
    """
    if isinstance(dataset, ConcatDataset):
        return _apply_test_set_concat_splitting(dataset, test_set, **split_kwargs)

    holdout_idx, rest_idx = _match_test_set_indices(dataset, test_set)
    if not holdout_idx:
        raise ValueError(f'test_set {test_set} matched no samples in the dataset')
    if not rest_idx:
        raise ValueError('test_set covers the entire dataset; nothing left to train on')

    test_subset = Subset(cast('Dataset', dataset), holdout_idx)
    remainder = Subset(cast('Dataset', dataset), rest_idx)

    val_fraction = split_kwargs.get('val_fraction')
    if val_fraction is None:
        return cast('Dataset', remainder), None, test_subset

    strategy: DatasetStrategy = dataset.dataset_strategy  # type: ignore[union-attr]
    strategy_kwargs = {k: v for k, v in split_kwargs.items() if k != 'test_fraction'}
    train_data, val_data = cast(
        'tuple[Subset, Subset]',
        strategy.split(remainder, fraction=1.0 - val_fraction, **strategy_kwargs),
    )
    return train_data, val_data, test_subset


def _apply_test_set_concat_splitting(
    dataset: ConcatDataset, test_set: list[str], **split_kwargs: Any
) -> FractionalSplitResult:
    """Hold out explicit test samples from each sub-dataset, then split remainders."""
    per_sub: list[tuple[Dataset, list[int], list[int]]] = []
    total_holdout = 0
    for sub in dataset.datasets:
        holdout_idx, rest_idx = _match_test_set_indices(sub, test_set)
        total_holdout += len(holdout_idx)
        per_sub.append((sub, holdout_idx, rest_idx))

    if total_holdout == 0:
        raise ValueError(f'test_set {test_set} matched no samples in the dataset')

    test_subsets = [Subset(sub, h) for sub, h, _ in per_sub if h]
    test: ConcatDataset | None = ConcatDataset(test_subsets) if test_subsets else None

    val_fraction = split_kwargs.get('val_fraction')
    strategy_kwargs = {k: v for k, v in split_kwargs.items() if k != 'test_fraction'}
    train_subsets: list[Dataset] = []
    val_subsets: list[Dataset] = []
    for sub, holdout_idx, rest_idx in per_sub:
        if not rest_idx:
            continue  # entire sub-dataset held out
        remainder = Subset(sub, rest_idx) if holdout_idx else sub
        if val_fraction is None:
            train_subsets.append(remainder)
            continue
        strategy: DatasetStrategy = sub.dataset_strategy  # type: ignore[union-attr]
        train_data, val_data = cast(
            'tuple[Dataset, Dataset | None]',
            strategy.split(remainder, fraction=1.0 - val_fraction, **strategy_kwargs),
        )
        train_subsets.append(train_data)
        if val_data is not None:
            val_subsets.append(val_data)

    if not train_subsets:
        raise ValueError('test_set covers the entire dataset; nothing left to train on')

    train = ConcatDataset(train_subsets)
    val = ConcatDataset(val_subsets) if val_subsets else None
    return train, val, test


def _apply_single_dataset_splitting(
    dataset: AnyDataset, **split_kwargs: Any
) -> tuple[Subset, Subset | None, Subset | None]:
    """Apply fractional splitting for a single dataset using its strategy."""
    val_fraction: float = split_kwargs.get('val_fraction', 0.0)
    test_fraction: float = split_kwargs.get('test_fraction', 0.0)
    train_fraction = 1.0 - val_fraction - test_fraction

    strategy: DatasetStrategy = dataset.dataset_strategy  # type: ignore[union-attr]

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
