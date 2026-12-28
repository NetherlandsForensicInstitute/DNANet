"""Tests for HIDDataset — file discovery, annotation mapping, and loading."""

import numpy as np
import pytest

from tests.conftest import RD_DIR
from dnanet.data.image import HIDImage
from dnanet.data.strategies import NFIRnDStrategy, PowerPlexFusion6CStrategy
from dnanet.data.hid_dataset import HIDDataset


def _make_hid_dataset(**kwargs) -> HIDDataset:
    """Build an HIDDataset using the current constructor contract."""
    return HIDDataset(
        root=RD_DIR,
        cache_dir='/tmp/var/hiddataset-tests/',
        scaling_strategy=PowerPlexFusion6CStrategy(),
        dataset_strategy=NFIRnDStrategy('DTH'),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Ladder path loading (static method)
# ---------------------------------------------------------------------------

# class TestLadderPathLoading:
#     def test_loads_real_csv(self, nfi_rnd_kit):
#         mapping = HIDDataset._load_ladder_paths(RD_DIR / "best_ladder_paths.csv")
#         assert len(mapping) > 0

#     def test_empty_rows_skipped(self, nfi_rnd_kit, tmp_path):
#         csv_path = tmp_path / "ladders.csv"
#         csv_path.write_text("image_path,ladder_path\n,\nsample1,ladder1\n")
#         mapping = HIDDataset._load_ladder_paths(csv_path)
#         assert len(mapping) == 1


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestHIDDatasetValidation:
    def test_invalid_adjustment_raises(self, nfi_rnd_kit):
        with pytest.raises(ValueError, match='adjustment_of_annotations'):
            _make_hid_dataset(adjustment_of_annotations='bad')

    def test_empty_root_raises(self, nfi_rnd_kit, tmp_path):
        empty_dir = tmp_path / 'empty'
        empty_dir.mkdir()
        with pytest.raises(ValueError, match='Path does not contain the necessary ladder mapping'):
            HIDDataset(
                root=empty_dir,
                scaling_strategy=PowerPlexFusion6CStrategy(),
                dataset_strategy=NFIRnDStrategy('DTH'),
                cache_dir='/tmp/var/hiddataset-tests/',
            )


# ---------------------------------------------------------------------------
# Integration: loading from test resources
# ---------------------------------------------------------------------------


class TestHIDDatasetIntegration:
    def test_load_from_rd_dir(self, nfi_rnd_kit):
        """Load from test resources — should find 2 sample HID files."""
        ds = _make_hid_dataset()
        assert len(ds) == 2

    def test_images_have_correct_shape(self, nfi_rnd_kit):
        ds = _make_hid_dataset()
        for img in ds:
            assert img.data is not None
            assert img.data.shape == (5, 4096)

    def test_limit_parameter(self, nfi_rnd_kit):
        ds = _make_hid_dataset(limit=1)
        assert len(ds) == 1

    def test_repr(self, nfi_rnd_kit):
        ds = _make_hid_dataset()
        r = repr(ds)
        assert 'HIDDataset' in r
        assert 'RD' in r

    def test_indexing_returns_loaded_image(self, nfi_rnd_kit):
        ds = _make_hid_dataset()
        img = ds[0]

        assert img.data is not None
        assert img.data.shape == (5, 4096)

    def test_annotations_populated(self, nfi_rnd_kit):
        """Images with annotation mapping should have non-None annotations."""
        ds = _make_hid_dataset()
        annotated = [img for img in ds if img.annotation is not None]
        assert len(annotated) > 0, 'Expected at least one image with annotation'

    def test_adjustment_top(self, nfi_rnd_kit):
        """Loading with annotation adjustment should not crash."""
        ds = _make_hid_dataset(adjustment_of_annotations='top')
        assert len(ds) >= 1

    def test_annotation_peak_threshold_controls_adjustment(self, nfi_rnd_kit):
        """Regression test: the annotation-adjustment threshold was hard-coded
        to 0 and no config value reached it. annotation_peak_threshold must
        reach the adjustment: an unreachable threshold removes all peaks."""
        ds_low = _make_hid_dataset(adjustment_of_annotations='top', annotation_peak_threshold=0)
        ds_high = _make_hid_dataset(adjustment_of_annotations='top', annotation_peak_threshold=10**9)

        low_anns = [img.annotation for img in ds_low if img.annotation is not None]
        high_anns = [img.annotation for img in ds_high if img.annotation is not None]

        assert low_anns, 'Expected annotated images'
        assert any(a.data.any() for a in low_anns), 'threshold=0 should keep adjusted peaks'
        assert high_anns, 'Expected annotated images'
        assert not any(a.data.any() for a in high_anns), (
            'unreachable threshold should remove all adjusted peaks'
        )

    def test_baseline_method_changes_loaded_data(self, nfi_rnd_kit):
        """Regression guard: baseline_method must reach the data loading.
        classic and superior baseline subtraction produce different signals,
        and the cache key must keep the two caches apart."""
        ds_superior = _make_hid_dataset(baseline_method='superior')
        ds_classic = _make_hid_dataset(baseline_method='classic')

        assert ds_superior._cache_dir != ds_classic._cache_dir

        differs = False
        for i in range(len(ds_superior)):
            a, b = ds_superior[i], ds_classic[i]
            if a.data is not None and b.data is not None and not np.array_equal(a.data, b.data):
                differs = True
                break
        assert differs, 'classic and superior baseline must produce different data'

    def test_set_transform_public_api(self, nfi_rnd_kit):
        """Regression test (B6): swapping the dataset transform used to poke
        the private ``_transform`` attribute. The public set_transform() must
        apply the given transform to __getitem__ items, and None removes it."""
        ds = _make_hid_dataset()
        seen = []

        def fake_transform(image):
            seen.append(image)
            return 'transformed'

        ds.set_transform(fake_transform)
        assert ds[0] == 'transformed'
        assert len(seen) == 1

        ds.set_transform(None)
        assert isinstance(ds[0], HIDImage)
        assert len(seen) == 1


class TestHuggingFaceDownload:
    def test_downloads_when_repo_id_given(self, monkeypatch):
        calls = []

        def fake_ensure(root, repo_id, revision=None):
            calls.append((str(root), repo_id, revision))
            return root

        monkeypatch.setattr('dnanet.data.hid_dataset.ensure_dataset', fake_ensure)
        _make_hid_dataset(hf_repo_id='org/name', hf_revision='v1')
        assert calls == [(str(RD_DIR), 'org/name', 'v1')]

    def test_no_download_without_repo_id(self, monkeypatch):
        def fail(*args, **kwargs):
            raise AssertionError('should not download')

        monkeypatch.setattr('dnanet.data.hid_dataset.ensure_dataset', fail)
        _make_hid_dataset()
