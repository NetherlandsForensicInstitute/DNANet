"""Synthetic profiles and configs for tests that run the real tasks end to end."""

from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from torch.utils.data import Dataset

import dnanet
from dnanet.data.image import HIDImage
from dnanet.data.dataset import TransformableDataset
from dnanet.core.annotation import ScanpointAnnotation
from dnanet.data.strategies import NFIRnDStrategy, PowerPlexFusion6CStrategy


CONF_DIR = Path(dnanet.__file__).parents[2] / 'conf'

# Overrides that keep a real train/evaluate/cross-validate run down to seconds.
TINY_MODEL = (
    'model.architecture.depth=1',
    'model.architecture.num_filters=2',
    'model.architecture.kernel_size=[3,3]',
)
TINY_RUN = (*TINY_MODEL, 'train.max_epochs=1', 'train.num_workers=0', 'train.batch_size=4')


def compose_config(*overrides: str, **kwargs):
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        return compose('config', overrides=list(overrides), **kwargs)


class SyntheticProfiles(Dataset, TransformableDataset):
    """Twelve in-memory R&D-style profiles, two replicates in each of six mixture folders.

    Labelled scanpoints have an RFU of at least ``PEAK_RFU``, the rest stays below 300.
    """

    PEAK_RFU = 9000
    root = Path('/synthetic')

    def __init__(self, strategy=None, transform=None, ignored_value: int | None = None) -> None:
        rng = np.random.default_rng(0)
        scaling = PowerPlexFusion6CStrategy()
        self._transform = transform
        self._strategy = strategy or NFIRnDStrategy('ground_truth')
        self._images = []
        for mixture in range(1, 7):
            for replicate in (1, 2):
                image = HIDImage(
                    path=self.root
                    / f'Mixture dataset {mixture}'
                    / f'{mixture}A2_A0{replicate}_01.hid',
                    scaling_strategy=scaling,
                )
                labels = (rng.random((6, 64)) > 0.8).astype(np.int8)
                signal = rng.random((6, 64)) * 300 + labels.astype(int) * self.PEAK_RFU
                if ignored_value is not None:
                    labels[:, :8] = ignored_value
                image._data = signal.astype(np.int16)
                image._scaler = np.arange(64.0)
                image.annotation = ScanpointAnnotation(labels)
                self._images.append(image)

    @property
    def images(self):
        return self._images

    @property
    def transform(self):
        return self._transform

    @property
    def dataset_strategy(self):
        return self._strategy

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, index):
        image = self._images[index]
        return self._transform(image) if self._transform else image


class ScaleInput:
    """Minimal augmentation: multiplies the input of an ``(input, target)`` item."""

    def __init__(self, factor: float) -> None:
        self.factor = factor

    def __call__(self, item):
        x, y = item
        return x * self.factor, y
