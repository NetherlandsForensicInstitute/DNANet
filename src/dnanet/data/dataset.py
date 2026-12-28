import abc
from typing import List

from dnanet.data.image import HIDImage
from dnanet.data.strategies import DatasetStrategy
from dnanet.data.transformer import TransformDataCallable


class TransformableDataset(abc.ABC):  # noqa: D101
    @property
    @abc.abstractmethod
    def images(self) -> List[HIDImage]:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def transform(self) -> TransformDataCallable | None:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def dataset_strategy(self) -> DatasetStrategy:
        raise NotImplementedError

    def set_transform(self, transform: TransformDataCallable | None) -> None:
        """Set the transform applied to each item by ``__getitem__``.

        Public replacement for assigning ``dataset._transform`` directly
        (used, e.g., by the evaluate task to switch in an inference-time
        transform). Pass ``None`` to remove the transform.
        """
        self._transform = transform
