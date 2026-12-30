"""Tests for the ``baseline_method`` and ``data_loading_strategy`` options on real HID files."""

import numpy as np
import pytest

from tests.conftest import RD_DIR
from dnanet.data.image import HIDImage
from dnanet.data.strategies import NFIRnDStrategy, PowerPlexFusion6CStrategy
from dnanet.data.hid_dataset import HIDDataset


SCALING = PowerPlexFusion6CStrategy()


def _dataset(cache_dir, **kwargs) -> HIDDataset:
    return HIDDataset(
        root=RD_DIR,
        cache_dir=cache_dir,
        scaling_strategy=SCALING,
        dataset_strategy=NFIRnDStrategy('DTH'),
        **kwargs,
    )


def _signal(path, **kwargs):
    return HIDImage(path=path, scaling_strategy=SCALING, **kwargs).data


@pytest.mark.parametrize('method', ['classic', 'enhanced'])
def test_cache_is_built_with_the_selected_baseline(tmp_path, method):
    """Both the cached signal and the label adjustment must use the selected baseline."""
    # Choose a threshold between the heights one labelled peak has under both baselines, so that
    # the adjustment gives different labels depending on the baseline it runs on.
    default = _dataset(tmp_path, adjustment_of_annotations='top')
    first = default.get_image(0)
    labelled = first.annotation.data == 1
    heights = np.stack([first.data[labelled], _signal(first.path, baseline_method=method)[labelled]])
    threshold = int(heights[:, np.argmax(np.abs(np.diff(heights, axis=0)))].max())
    options = {'adjustment_of_annotations': 'top', 'annotation_peak_threshold': threshold}
    dataset = _dataset(tmp_path, baseline_method=method, **options)
    default = _dataset(tmp_path, **options)
    changed = 0
    for index, stub in enumerate(dataset.images):
        cached_signal, cached_labels, scaler = dataset._reader.get_row(index)
        expected_signal = _signal(stub.path, baseline_method=method)
        np.testing.assert_array_equal(cached_signal, expected_signal)
        np.testing.assert_array_equal(dataset[index].data, expected_signal)

        image = dataset.get_image(index)
        expected_labels = HIDDataset._translate_allele_to_scanpoint_annotation(
            allele_annotation=image.allele_annotation,
            adjusted_panel=image.adjusted_panel,
            scaler=scaler,
            scaling_strategy=SCALING,
            profile_data=expected_signal,
            adjustment_type='top',
            threshold=threshold,
        ).data[:-1]
        np.testing.assert_array_equal(cached_labels, expected_labels)
        changed += (cached_labels != default._reader.get_row(index)[1]).sum()
    assert changed, 'the baselines must lead to different labels for this check to mean anything'


@pytest.mark.parametrize('strategy', ['raw', 'analyzed'])
def test_items_honour_the_data_loading_strategy(tmp_path, strategy):
    """Items used to be read with the 'superior' strategy, whatever was configured."""
    dataset = _dataset(tmp_path, data_loading_strategy=strategy)
    path = dataset.images[0].path
    np.testing.assert_array_equal(dataset[0].data, _signal(path, data_loading_strategy=strategy))
    assert not np.array_equal(dataset[0].data, _signal(path))


@pytest.mark.parametrize('strategy', ['superior', 'raw'])
def test_unknown_baseline_is_rejected_before_any_work(tmp_path, monkeypatch, strategy):
    """Also when the loading strategy does not use the baseline."""

    def fail(*args, **kwargs):
        raise AssertionError('must validate before touching the data')

    monkeypatch.setattr('dnanet.data.hid_dataset.ensure_dataset', fail)
    with pytest.raises(ValueError, match='Unknown baseline method'):
        _dataset(
            tmp_path, baseline_method='nope', data_loading_strategy=strategy, hf_repo_id='org/name'
        )


def test_existing_positional_image_arguments_keep_their_place():
    image = HIDImage('x.hid', SCALING, None, False, None, None, True, 'raw', 40, {'key': 'value'})
    assert image.meta == {'key': 'value'}
    assert image.baseline_method == 'superior'
