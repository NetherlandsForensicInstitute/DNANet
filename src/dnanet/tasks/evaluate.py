"""Evaluation task — load a trained model and compute metrics.

Design pattern: **Facade**
    Single entry point for model evaluation. Loads a checkpoint, runs
    predictions on the dataset, computes configured metrics, and saves
    results.

Usage::

    dnanet task=evaluate checkpoint=/path/to/best.ckpt
    dnanet task=evaluate checkpoint=/path/to/best.ckpt evaluate=segmentation
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, List, Mapping
from pathlib import Path

import numpy as np
import lightning as L
from loguru import logger
from omegaconf import OmegaConf, DictConfig, ListConfig
from hydra.utils import get_class, instantiate
from torch.utils.data import ConcatDataset

from dnanet.tasks.train import _build_logger


if TYPE_CHECKING:
    from torch.utils.data import Dataset

    from dnanet.modules import BaseTaskModule
    from dnanet.data.transformer import TransformDataCallable


def _apply_active_transform(dataset: Dataset, transform: TransformDataCallable) -> None:
    """Apply the inference-time transform through the public set_transform API.

    Covers every dataset inside a ConcatDataset. Datasets without transform
    support are skipped with a warning instead of being silently poked.
    """
    from dnanet.data.dataset import TransformableDataset

    targets = dataset.datasets if isinstance(dataset, ConcatDataset) else [dataset]
    for ds in targets:
        if isinstance(ds, TransformableDataset):
            ds.set_transform(transform)
        else:
            logger.warning('Dataset {} has no transform support; skipping', type(ds).__name__)


def _as_2d_array(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3 and array.shape[-1] == 1:
        return array[..., 0]
    return array


def _save_results(
    results: List[Mapping[str, float]],
    output_dir: str,
    filename: str = 'metrics.json',
) -> Path:
    """Save metric results to JSON file."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics_path = output_path / filename
    metrics_path.write_text(json.dumps(results, indent=2))
    return metrics_path


def _build_callbacks(cfg: DictConfig) -> list[L.Callback]:
    """Build test-stage callbacks from evaluation config."""
    callbacks_cfg = cfg.evaluate.get('callbacks')
    if not callbacks_cfg:
        return []

    if isinstance(callbacks_cfg, DictConfig):
        callback_specs = callbacks_cfg.values()
    elif isinstance(callbacks_cfg, ListConfig):
        callback_specs = callbacks_cfg
    else:
        raise TypeError('evaluate.callbacks must be a mapping or list of Hydra callback configs.')

    return [instantiate(callback_cfg, _convert_='partial') for callback_cfg in callback_specs]


def resolve_splitting_args(cfg: DictConfig, checkpoint_cfg: DictConfig) -> dict:
    """Resolve splitting arguments for evaluation.

    Precedence:
    1. ``cfg.splitting`` — an explicit empty mapping means "evaluate on the
       entire dataset" (e.g. a separate test set or negative controls).
    2. ``checkpoint_cfg.splitting`` — the splitting used during training.

    Returns:
        A plain dict of splitting keyword arguments (possibly empty).

    Raises:
        ValueError: If neither config provides splitting arguments.
    """
    splitting = cfg.get('splitting')
    if splitting is not None and splitting == {}:
        logger.info('Found empty splitting arguments, using entire dataset for evaluation.')
        return {}
    if splitting:
        logger.info('Loading splitting arguments from provided config: {}.', splitting)
        return dict(splitting)
    checkpoint_splitting = checkpoint_cfg.get('splitting')
    if checkpoint_splitting:
        logger.info('Loading splitting arguments from checkpoint config: {}.', checkpoint_splitting)
        return dict(checkpoint_splitting)
    raise ValueError('Found unexpected splitting arguments.')


def run(
    cfg: DictConfig,
    dataset: Dataset | None = None,
) -> dict[str, float]:
    """Run evaluation with an optional pre-loaded dataset.

    This is the primary programmatic entry point. It loads a checkpoint,
    runs predictions on the dataset, computes metrics, and saves results.

    The dataset and splitting configs are by default removed so they can be
    extracted from the checkpoint config.

    Args:
        cfg: Composed Hydra config. Must include ``checkpoint`` path.
        dataset: The dataset to use, when none is specified, the dataset
            is loaded from the config.

    Returns:
        Dictionary of metric name -> value.
    """
    L.seed_everything(cfg.seed, workers=True)

    # -- Validate config ---------------------------------------------------
    checkpoint_path = cfg.get('checkpoint')
    if not checkpoint_path:
        raise ValueError(
            'Evaluation requires a checkpoint path. '
            'Set it via: dnanet task=evaluate checkpoint=/path/to/model.ckpt'
        )
    logger.info('Loading checkpoint: {}', checkpoint_path)

    checkpoint_dir = Path(checkpoint_path).parent.parent  # go up from /checkpoints/
    checkpoint_config_path = checkpoint_dir / 'config.yaml'

    if not checkpoint_config_path.exists():
        raise ValueError(f'Config file not found in checkpoint directory: {checkpoint_config_path}')

    # Load the original training config from checkpoint
    checkpoint_cfg = OmegaConf.load(checkpoint_config_path)
    if not isinstance(checkpoint_cfg, DictConfig):
        raise ValueError(f'Checkpoint config must be a YAML mapping: {checkpoint_config_path}')
    logger.info('Loaded checkpoint config from {}', checkpoint_config_path)

    # -- Build model and loss from checkpoint config -----------------------
    network = instantiate(checkpoint_cfg.model.architecture)
    loss_fn = instantiate(checkpoint_cfg.model.loss)

    eval_metrics = instantiate(cfg.evaluate.metrics, _convert_='partial')

    # -- Lightning module --------------------------------------------------
    # noinspection PyTypeChecker
    module_class: type[BaseTaskModule] = get_class(cfg.evaluate.lightning_module)

    model = module_class.load_from_checkpoint(
        checkpoint_path=checkpoint_path,
        metrics=eval_metrics,
        model=network,
        optimizer=None,
        loss_fn=loss_fn,
    )
    model.eval()
    logger.info('Model loaded: {}', type(network).__name__)

    # -- Data --------------------------------------------------------------
    if not dataset:
        if cfg.get('data') and 'name' in cfg.get('data', ''):
            data_cfg = cfg.get('data')
            logger.info('Loading data from provided data config...')
        elif data_cfg := checkpoint_cfg.get('data'):
            logger.info('Loading data from checkpoint data config...')
        else:
            raise ValueError('No data config provided. Set it via `dnanet data=<path/to/data.yaml>`')
        dataset = instantiate(data_cfg.dataset)

    # TODO: make combining the CLI config and checkpoint more intuitive in general
    if dataset is not None and 'data_transform_active' in cfg.get('model', ''):
        logger.info('Setting dataset transformer to: {}', cfg.model.data_transform_active._target_)
        _apply_active_transform(dataset, instantiate(cfg.model.data_transform_active))

    # Splitting arguments
    splitting_args = resolve_splitting_args(cfg, checkpoint_cfg)

    # load datamodule with the same seed and split from the checkpoint config
    datamodule = instantiate(
        checkpoint_cfg.train.data_module,
        dataset=dataset,
        batch_size=cfg.evaluate.get('batch_size', 1),
        num_workers=cfg.evaluate.get('num_workers', 0),
        **splitting_args,
    )
    datamodule.setup('test')

    # -- Predict -----------------------------------------------------------
    trainer = L.Trainer(
        default_root_dir=cfg.output_dir,
        callbacks=_build_callbacks(cfg),
        enable_progress_bar=True,
        logger=_build_logger(cfg),
        devices=1,
    )

    if trainer.logger is not None:
        trainer.logger.log_hyperparams(cfg)

    logger.info('Running predictions...')
    results = trainer.test(model, dataloaders=datamodule.test_dataloader())

    # -- Save results ------------------------------------------------------
    if results:
        metrics_path = _save_results(results, cfg.output_dir)
        logger.info('Results saved to {}', metrics_path)

    # Save config
    config_path = Path(cfg.output_dir) / 'config.yaml'
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(OmegaConf.to_yaml(cfg))

    # Optionally save predictions
    if cfg.evaluate.get('save_predictions', False):
        # TODO do not do a second loop of predictions to save them to disk
        pred_arrays = trainer.predict(
            model, dataloaders=datamodule.test_dataloader(), return_predictions=True
        )
        pred_dir = Path(cfg.output_dir) / cfg.evaluate.get('predictions_dir', 'predictions')
        pred_dir.mkdir(parents=True, exist_ok=True)
        for i, pred in enumerate(pred_arrays):
            np.save(pred_dir / f'prediction_{i:04d}.npy', pred)
        logger.info('Predictions` saved to {}', pred_dir)

    return results
