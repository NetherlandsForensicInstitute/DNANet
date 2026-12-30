"""End-to-end test for ignored targets: train and evaluate through the composed configs."""

import csv

import numpy as np
from hydra.utils import instantiate

from dnanet.tasks import train, evaluate
from tests.synthetic import TINY_RUN, SyntheticProfiles, compose_config
from dnanet.data.splitting import dataset_splitter
from dnanet.evaluation.metrics.per_RFU import load_rfu_outcome_npz


def test_ignored_targets_are_left_out_of_every_result(tmp_path):
    cfg = compose_config(
        'task=train',
        'splitting=train_val_test',
        'model.loss.ignore_index=-1',
        f'output_dir={tmp_path / "train"}',
        *TINY_RUN,
    )
    transform = instantiate(cfg.model.data_transform)
    train.run(cfg, SyntheticProfiles(transform=transform, ignored_value=-1))
    checkpoint = next((tmp_path / 'train' / 'checkpoints').glob('*.ckpt'))

    # The evaluation config does not repeat ignore_index; the checkpoint's loss defines it.
    dataset = SyntheticProfiles(ignored_value=-1)
    evaluate.run(
        compose_config(
            'task=evaluate',
            f'checkpoint="{checkpoint}"',
            f'output_dir={tmp_path / "eval"}',
            'evaluate.num_workers=0',
            '~evaluate.callbacks.allele_metrics',
            '~evaluate.callbacks.profile_plots',
            'evaluate.callbacks.per_rfu_outcomes.threshold=0',  # everything is called positive
        ),
        dataset,
    )

    _, _, test = dataset_splitter(dataset, **cfg.splitting)
    images = [dataset.images[i] for i in test.indices]
    labels = np.stack([image.annotation.data for image in images])
    signal = np.stack([image.data for image in images])
    outcomes = load_rfu_outcome_npz(tmp_path / 'eval' / 'per_rfu_outcomes.npz')
    np.testing.assert_array_equal(np.sort(outcomes['tp_rfus']), np.sort(signal[labels == 1]))
    np.testing.assert_array_equal(np.sort(outcomes['fp_rfus']), np.sort(signal[labels == 0]))
    assert outcomes['fn_rfus'].size == 0

    counts_file = next((tmp_path / 'eval' / 'confusion_matrix').glob('*counts.csv'))
    with open(counts_file, newline='') as f:
        counts = [[int(float(v)) for v in row[1:]] for row in list(csv.reader(f))[1:]]
    assert [sum(row) for row in counts] == [(labels == 0).sum(), (labels == 1).sum()]
