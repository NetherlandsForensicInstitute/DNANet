"""A rebuilt cache must hold exactly what a build from scratch would hold.

Every test compares the stored rows (signal, scanpoint labels, scaler, alleles
and panel) with those of a fresh build. ``HIDImage.data`` parses the HID file
again, so the rows are read through the cache reader.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import RD_DIR
from dnanet.data.strategies import NFIRnDStrategy, PowerPlexFusion6CStrategy
from dnanet.data.hid_dataset import HIDDataset
from dnanet.data.cache.layout import DATA_BIN, BUILD_FINGERPRINT_JSON, is_complete


@pytest.fixture
def root(tmp_path) -> Path:
    """A private copy of the R&D test resources, safe to edit."""
    return Path(shutil.copytree(RD_DIR, tmp_path / 'data'))


def _build(root: Path, cache_dir: Path | None) -> HIDDataset:
    return HIDDataset(
        root=root,
        cache_dir=cache_dir,
        scaling_strategy=PowerPlexFusion6CStrategy(),
        dataset_strategy=NFIRnDStrategy('DTH'),
    )


def _rows(ds: HIDDataset) -> dict[str, tuple]:
    reader = ds._reader
    return {
        entry.path: (
            *reader.get_row(entry.row),
            reader.allele_json(entry.allele_key),
            reader.panel_json(entry.panel_key),
        )
        for entry in ds._index
    }


def _same(a: dict[str, tuple], b: dict[str, tuple]) -> bool:
    return a.keys() == b.keys() and all(
        np.array_equal(x, y) for path in a for x, y in zip(a[path], b[path], strict=True)
    )


def _edit_labels(root: Path) -> None:
    """Remove the calls of a few markers from the analyst report."""
    report = root / 'txt_annotations_2024' / 'Dataset 1 DTH_AlleleReport.txt'
    lines = report.read_text().splitlines(keepends=True)
    kept = [line for line in lines if not any(m in line for m in ('D3S1358', 'FGA', 'TH01'))]
    assert len(kept) < len(lines)
    report.write_text(''.join(kept))


def _interrupt_build(monkeypatch, root: Path, cache_dir: Path) -> None:
    """Start a build that dies after writing its first row."""
    load_images = HIDDataset._load_images

    def interrupted(self, file_entries):
        images = load_images(self, file_entries)
        yield next(images)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(HIDDataset, '_load_images', interrupted)
        with pytest.raises(KeyboardInterrupt):
            _build(root, cache_dir)


def _count_parsed(monkeypatch) -> list[int]:
    """Record how many source files each following build parses."""
    counts: list[int] = []
    load_images = HIDDataset._load_images

    def counting(self, file_entries):
        counts.append(len(file_entries))
        yield from load_images(self, file_entries)

    monkeypatch.setattr(HIDDataset, '_load_images', counting)
    return counts


class TestStaleRebuild:
    def test_label_edit(self, root, tmp_path):
        before = _rows(_build(root, tmp_path / 'cache'))
        _edit_labels(root)

        rebuilt = _rows(_build(root, tmp_path / 'cache'))
        assert _same(rebuilt, _rows(_build(root, tmp_path / 'fresh')))
        for path in rebuilt:
            assert not np.array_equal(rebuilt[path][1], before[path][1])

    def test_reload_after_rebuild(self, root, tmp_path):
        _build(root, tmp_path / 'cache')
        _edit_labels(root)
        _build(root, tmp_path / 'cache')

        reloaded = _rows(_build(root, tmp_path / 'cache'))
        assert _same(reloaded, _rows(_build(root, tmp_path / 'fresh')))

    def test_deleted_sample(self, root, tmp_path):
        ds = _build(root, tmp_path / 'cache')
        assert len(ds) == 2
        Path(ds._index[0].path).unlink()

        rebuilt = _build(root, tmp_path / 'cache')
        assert len(rebuilt) == 1
        assert _same(_rows(rebuilt), _rows(_build(root, tmp_path / 'fresh')))

    def test_open_reader_keeps_its_rows(self, root, tmp_path):
        ds = _build(root, tmp_path / 'cache')
        before = _rows(ds)
        _edit_labels(root)
        _build(root, tmp_path / 'cache')

        assert _same(_rows(ds), before)


class TestWithoutCacheDir:
    @pytest.fixture(autouse=True)
    def _clean_up(self):
        self.cache_dirs: set[Path] = set()
        yield
        for path in self.cache_dirs:
            shutil.rmtree(path, ignore_errors=True)

    def _build(self, root: Path) -> HIDDataset:
        ds = _build(root, None)
        self.cache_dirs.add(ds._cache_dir)
        return ds

    def test_second_construction_sees_edited_labels(self, root, tmp_path):
        self._build(root)
        _edit_labels(root)
        assert _same(_rows(self._build(root)), _rows(_build(root, tmp_path / 'fresh')))

    def test_repeated_construction_does_not_grow(self, root):
        first = self._build(root)
        rows, size = _rows(first), (first._cache_dir / DATA_BIN).stat().st_size

        second = self._build(root)
        assert _same(_rows(second), rows)
        assert (second._cache_dir / DATA_BIN).stat().st_size == size


class TestInterruptedBuild:
    def test_resumes_when_nothing_changed(self, root, tmp_path, monkeypatch):
        _interrupt_build(monkeypatch, root, tmp_path / 'cache')
        parsed = _count_parsed(monkeypatch)

        ds = _build(root, tmp_path / 'cache')
        assert parsed == [1], 'the row written before the interruption should be reused'
        assert _same(_rows(ds), _rows(_build(root, tmp_path / 'fresh')))
        assert is_complete(ds._cache_dir)
        assert not (ds._cache_dir / BUILD_FINGERPRINT_JSON).exists()

    def test_discarded_when_labels_changed(self, root, tmp_path, monkeypatch):
        _interrupt_build(monkeypatch, root, tmp_path / 'cache')
        _edit_labels(root)

        resumed = _rows(_build(root, tmp_path / 'cache'))
        assert _same(resumed, _rows(_build(root, tmp_path / 'fresh')))

    def test_discarded_without_recorded_sources(self, root, tmp_path, monkeypatch):
        """Builds interrupted before the record existed cannot be verified."""
        _interrupt_build(monkeypatch, root, tmp_path / 'cache')
        (record,) = (tmp_path / 'cache').rglob(BUILD_FINGERPRINT_JSON)
        record.unlink()
        _edit_labels(root)

        resumed = _rows(_build(root, tmp_path / 'cache'))
        assert _same(resumed, _rows(_build(root, tmp_path / 'fresh')))

    def test_interrupted_rebuild_resumes(self, root, tmp_path, monkeypatch):
        _build(root, tmp_path / 'cache')
        _edit_labels(root)
        _interrupt_build(monkeypatch, root, tmp_path / 'cache')
        parsed = _count_parsed(monkeypatch)

        resumed = _rows(_build(root, tmp_path / 'cache'))
        assert parsed == [1]
        assert _same(resumed, _rows(_build(root, tmp_path / 'fresh')))

    def test_labels_edited_during_the_build(self, root, tmp_path, monkeypatch):
        """Labels are read when the build starts; a later edit must invalidate."""
        load_images = HIDDataset._load_images

        def edit_while_loading(self, file_entries):
            _edit_labels(root)
            yield from load_images(self, file_entries)

        with monkeypatch.context() as m:
            m.setattr(HIDDataset, '_load_images', edit_while_loading)
            _build(root, tmp_path / 'cache')

        assert _same(
            _rows(_build(root, tmp_path / 'cache')), _rows(_build(root, tmp_path / 'fresh'))
        )
