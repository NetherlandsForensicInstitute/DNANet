"""Input preprocessing for inference, matched to how the checkpoint was trained."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterator
from dataclasses import dataclass

from loguru import logger
from omegaconf import OmegaConf, DictConfig

from dnanet.data.preprocessing.baseline import get_baseline_method


if TYPE_CHECKING:
    from pathlib import Path
    from collections.abc import Mapping


@dataclass(frozen=True)
class InputPreprocessing:
    """How a HID file is turned into model input.

    The defaults match the released checkpoints: raw RFU after 'superior'
    baseline subtraction.

    Args:
        log_scale: Apply log1p scaling to the model input.
        max_rfu: RFU ceiling for normalising the model input, or None.
        baseline_method: Baseline subtraction method, used with the 'superior'
            loading strategy.
        data_loading_strategy: 'raw', 'analyzed' or 'superior'.
    """

    log_scale: bool = False
    max_rfu: int | None = None
    baseline_method: str = 'superior'
    data_loading_strategy: str = 'superior'

    def __post_init__(self) -> None:
        get_baseline_method(self.baseline_method)  # raises on unknown names

    @classmethod
    def for_checkpoint(cls, checkpoint: Path, **options: Any) -> InputPreprocessing:
        """Read the preprocessing from the training config of a checkpoint.

        The config is expected where training writes it, relative to the
        checkpoint: ``<output_dir>/checkpoints/<name>.ckpt`` next to
        ``<output_dir>/config.yaml``. Without it, the defaults apply.

        Args:
            checkpoint: Path to the checkpoint.
            **options: Field values that take precedence over the training
                config. ``None`` means not given; ``max_rfu=0`` turns the
                normalisation off.

        Raises:
            ValueError: If the training config is ambiguous about an option that
                is not given explicitly.
        """
        given = {name: value for name, value in options.items() if value is not None}
        config_path = checkpoint.parent.parent / 'config.yaml'
        trained_with: dict[str, Any] = {}
        if config_path.is_file():
            trained_with = _from_training_config(OmegaConf.load(config_path), skip=given)
            source = str(config_path)
        else:
            source = 'defaults'
            logger.warning(
                'No training config at {}: assuming the model was trained on unscaled RFU with '
                "the 'superior' baseline, except for options given explicitly",
                config_path,
            )

        values = {**trained_with, **given}
        if values.get('max_rfu') == 0:
            values['max_rfu'] = None
        preprocessing = cls(**values)
        logger.info('Input preprocessing ({}): {}', source, preprocessing)
        return preprocessing


def _from_training_config(config: Any, skip: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the options that the model was trained with, except those in ``skip``."""
    options: dict[str, Any] = {}

    transform = OmegaConf.select(config, 'model.data_transform')
    if transform is not None:
        target = str(transform.get('_target_', ''))
        if target.endswith('.SegmentationTransformer'):
            # Configs that predate these options were trained on unscaled RFU.
            options['log_scale'] = transform.get('log_scale', False)
            options['max_rfu'] = transform.get('max_rfu')
        else:
            logger.warning(
                'The model was trained with {}, which inference does not apply; its input is '
                'only scaled with the log_scale and max_rfu options',
                target or 'an unknown transform',
            )

    datasets = list(_hid_datasets(OmegaConf.select(config, 'data.dataset')))
    for name in ('baseline_method', 'data_loading_strategy'):
        if name in skip or not datasets:
            continue
        values = {_dataset_option(dataset, name) for dataset in datasets}
        if len(values) > 1:
            raise ValueError(
                f'The model was trained on datasets with different values for {name}: '
                f'{sorted(values)}. Pass {name} explicitly.'
            )
        options[name] = values.pop()
    return options


def _hid_datasets(config: Any) -> Iterator[DictConfig]:
    """Yield the HID dataset configs within a (wrapped or concatenated) dataset config."""
    if not isinstance(config, DictConfig):
        return
    if config.get('datasets') is not None:
        for dataset in config.datasets:
            yield from _hid_datasets(dataset)
    elif config.get('base_dataset') is not None:
        yield from _hid_datasets(config.base_dataset)
    else:
        yield config


def _dataset_option(dataset: DictConfig, name: str) -> str:
    # Before baseline_method existed, training always read 'superior' data, even
    # when another data_loading_strategy was configured.
    if 'baseline_method' not in dataset:
        return 'superior'
    return dataset.get(name, 'superior')
