"""Ignored targets must be left out of the metrics as well as the loss, in real Trainer runs."""

import torch
import pytest
import lightning as L
from torch.optim import SGD
from torchmetrics import MetricCollection
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import BinaryF1Score, MulticlassF1Score

from dnanet.models.loss import DiceLoss
from dnanet.models.unet import UNet
from dnanet.modules.segmentation import SegmentationModule, MultiClassSegmentationModule


SHAPE = (4, 5, 64)


def _targets(num_classes: int, ignore_index: int | None) -> torch.Tensor:
    y = torch.randint(0, num_classes, SHAPE, generator=torch.Generator().manual_seed(0))
    if ignore_index is not None:
        y[:, 0] = ignore_index
        y[0] = ignore_index  # one sample without any usable position
    return y


def _run(module, y):
    """Fit and test for one epoch; return the logged metrics and the test-step predictions."""
    x = torch.randn(SHAPE, generator=torch.Generator().manual_seed(1))
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    preds = []

    class Collect(L.Callback):
        def on_test_batch_end(self, trainer, pl_module, outputs, *args):
            preds.append(outputs['preds'])

    trainer = L.Trainer(
        max_epochs=1,
        accelerator='cpu',
        callbacks=[Collect()],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, loader, loader)
    metrics = dict(trainer.callback_metrics)
    trainer.test(module, loader, verbose=False)
    return {**metrics, **trainer.callback_metrics}, torch.cat(preds)


def _multiclass_module(loss_ignores, module_ignores=None):
    network = UNet(depth=1, kernel_size=(3, 3), num_filters=2, out_channels=3)
    return MultiClassSegmentationModule(
        model=network,
        loss_fn=torch.nn.CrossEntropyLoss(ignore_index=loss_ignores),
        optimizer=SGD(network.parameters(), lr=0.01),
        metrics=MetricCollection({'f1': MulticlassF1Score(num_classes=3, average='macro')}),
        ignore_index=module_ignores,
    )


@pytest.mark.parametrize(
    ('loss_ignores', 'module_ignores'),
    [
        (-1, -1),
        (-1, None),  # evaluation loads the module without this option
        (-100, None),  # the default of CrossEntropyLoss
        (0, 0),
    ],
)
def test_multiclass_metrics_skip_ignored_targets(loss_ignores, module_ignores):
    y = _targets(3, loss_ignores)
    metrics, preds = _run(_multiclass_module(loss_ignores, module_ignores), y)

    # Callbacks still get complete predictions, one per profile.
    assert preds.shape == SHAPE
    keep = y != loss_ignores
    expected = MulticlassF1Score(num_classes=3, average='macro')(preds[keep], y[keep])
    assert metrics['test/f1'] == pytest.approx(expected.item())
    assert {'train/f1', 'val/f1'} <= set(metrics)


def test_binary_metrics_skip_targets_ignored_by_the_dice_loss():
    """Unfiltered, the binary metrics reject targets other than 0 and 1."""
    y = _targets(2, -1)
    network = UNet(depth=1, kernel_size=(3, 3), num_filters=2)
    module = SegmentationModule(
        model=network,
        loss_fn=DiceLoss(ignore_index=-1),
        optimizer=SGD(network.parameters(), lr=0.01),
        metrics=MetricCollection({'f1': BinaryF1Score()}),
    )
    metrics, preds = _run(module, y)

    assert preds.shape == SHAPE
    keep = y != -1
    assert metrics['test/f1'] == pytest.approx(BinaryF1Score()(preds[keep], y[keep]).item())
    assert {'train/f1', 'val/f1'} <= set(metrics)
