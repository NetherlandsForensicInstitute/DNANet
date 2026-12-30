"""Tests for the ``annotation_peak_threshold`` option of HIDDataset, on real HID files."""

import csv
import inspect

import numpy as np
import pytest

from tests.conftest import RD_DIR
from dnanet.core.constants import LabelCategory
from dnanet.data.strategies import NFIRnDStrategy, PowerPlexFusion6CStrategy
from dnanet.data.hid_dataset import HIDDataset


PROFILE = '1A2_A01_01'


def _dataset(cache_dir, strategy=None, **kwargs) -> HIDDataset:
    return HIDDataset(
        root=RD_DIR,
        cache_dir=cache_dir,
        scaling_strategy=PowerPlexFusion6CStrategy(),
        dataset_strategy=strategy or NFIRnDStrategy('DTH'),
        **kwargs,
    )


def _image(dataset, stem=PROFILE):
    return next(img for img in dataset if img.path.stem == stem)


def test_threshold_drops_exactly_the_labels_below_it(tmp_path):
    """Labelled scanpoints below the threshold disappear, the others stay."""
    every_top = _image(_dataset(tmp_path, adjustment_of_annotations='top'))
    heights = every_top.data[every_top.annotation.data == 1]
    threshold = int(np.median(heights))
    assert (heights < threshold).any() and (heights > threshold).any()

    image = _image(
        _dataset(tmp_path, adjustment_of_annotations='top', annotation_peak_threshold=threshold)
    )
    expected = (every_top.annotation.data == 1) & (every_top.data >= threshold)
    np.testing.assert_array_equal(image.annotation.data == 1, expected)
    # Removed labels remain in the allele annotation, which allele metrics use.
    assert image.allele_annotation.data == every_top.allele_annotation.data


def test_threshold_applies_to_span_annotations(tmp_path):
    """The span path adjusts per class and must honour the threshold as well."""
    signal = _image(_dataset(tmp_path / 'cache')).data[0]
    high = int(np.argmax(signal))
    # A clearly lower local maximum, away from the main peak.
    candidates = [
        i
        for i in range(10, len(signal) - 10)
        if signal[i] == signal[i - 5 : i + 6].max()
        and 50 < signal[i] < signal[high] / 2
        and abs(i - high) > 50
    ]
    low = candidates[0]

    spans = tmp_path / 'spans'
    spans.mkdir()
    with open(spans / 'spans.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['profile', 'user', 'dye', 'x0', 'x1', 'category'])
        for centre in (high, low):
            writer.writerow(
                [PROFILE, 'a', 'blue', centre - 4, centre + 5, LabelCategory.ALLELE.display_name]
            )
    strategy = NFIRnDStrategy('span', span_annotations_path=spans)

    def labelled(threshold):
        dataset = _dataset(
            tmp_path / 'cache',
            strategy,
            adjustment_of_annotations='top',
            annotation_peak_threshold=threshold,
        )
        return set(np.flatnonzero(_image(dataset).annotation.data[0]))

    low_height, high_height = int(signal[low]), int(signal[high])
    assert len(labelled(0)) == 2
    kept = labelled((low_height + high_height) // 2)
    assert len(kept) == 1
    assert signal[kept.pop()] == high_height


@pytest.mark.parametrize('value', [None, 'high', True])
def test_invalid_threshold_is_rejected_before_any_work(tmp_path, value, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError('must validate before touching the data')

    monkeypatch.setattr('dnanet.data.hid_dataset.ensure_dataset', fail)
    with pytest.raises(ValueError, match='annotation_peak_threshold must be a number'):
        _dataset(
            tmp_path,
            adjustment_of_annotations='top',
            annotation_peak_threshold=value,
            hf_repo_id='org/name',
        )


def test_existing_positional_parameters_keep_their_place():
    parameters = list(inspect.signature(HIDDataset).parameters)
    assert parameters[-1] == 'annotation_peak_threshold'
    assert parameters.index('cache_validate') == 12
