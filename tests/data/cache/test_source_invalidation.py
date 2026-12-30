"""Editing any file the labels or panels came from must rebuild the cache.

Each test edits one source, loads the dataset again and compares the stored
labels with a build from scratch in another cache directory.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tests.conftest import RD_DIR
from dnanet.core.constants import LabelCategory
from dnanet.data.strategies import (
    NFIRnDStrategy,
    PowerPlexFusion6CStrategy,
)
from dnanet.data.hid_dataset import HIDDataset
from dnanet.data.cache.fingerprint import read_fingerprint


def _rows(ds: HIDDataset) -> dict[str, tuple]:
    reader = ds._reader
    return {
        entry.path: (
            reader.get_row(entry.row)[1].tobytes(),
            reader.allele_json(entry.allele_key),
            reader.panel_json(entry.panel_key),
        )
        for entry in ds._index
    }


def _assert_edit_is_picked_up(build, edit, tmp_path: Path) -> None:
    before = _rows(build(tmp_path / 'cache'))
    edit()
    after = _rows(build(tmp_path / 'cache'))
    assert after != before
    assert after == _rows(build(tmp_path / 'fresh'))


@pytest.fixture
def rd_root(tmp_path) -> Path:
    root = Path(shutil.copytree(RD_DIR, tmp_path / 'data'))
    (root / 'References').mkdir()
    _write_reference(root, '1A', '14', '15')
    _write_reference(root, '1B', '16', '17')
    return root


def _write_reference(root: Path, donor: str, allele1: str, allele2: str) -> None:
    (root / 'References' / f'{donor}.csv').write_text(
        f'Marker;Allele1;Allele2\nD3S1358;{allele1};{allele2}\nTH01;6;9.3\n'
    )


def _write_spans(directory: Path, end: int) -> None:
    directory.mkdir(exist_ok=True)
    category = LabelCategory.label_names()[1]
    rows = [f'{hid},a,blue,1000,{end},{category}\n' for hid in ('1A2_A01_01.hid', '1A2_E01_13.hid')]
    (directory / 'spans.csv').write_text('profile,user,dye,x0,x1,category\n' + ''.join(rows))


class TestRnD:
    @staticmethod
    def _builder(root: Path, *args, **kwargs):
        return lambda cache_dir: HIDDataset(
            root=root,
            cache_dir=cache_dir,
            scaling_strategy=PowerPlexFusion6CStrategy(),
            dataset_strategy=NFIRnDStrategy(*args, **kwargs),
        )

    def test_donor_reference(self, rd_root, tmp_path):
        _assert_edit_is_picked_up(
            self._builder(rd_root, 'ground_truth'),
            lambda: _write_reference(rd_root, '1B', '12', '18'),
            tmp_path,
        )

    def test_ladder_file(self, rd_root, tmp_path):
        ladders = rd_root / 'Raw data .HID files'
        _assert_edit_is_picked_up(
            self._builder(rd_root, 'DTH'),
            lambda: shutil.copy(ladders / 'Ladder_H03_24.hid', ladders / 'Ladder_G03_21.hid'),
            tmp_path,
        )

    def test_span_annotations_in_the_dataset(self, rd_root, tmp_path):
        _write_spans(rd_root / 'span_annotations', 1050)
        _assert_edit_is_picked_up(
            self._builder(rd_root, 'span'),
            lambda: _write_spans(rd_root / 'span_annotations', 1090),
            tmp_path,
        )

    def test_span_annotations_elsewhere(self, rd_root, tmp_path):
        spans = tmp_path / 'my_spans'
        _write_spans(spans, 1050)
        _assert_edit_is_picked_up(
            self._builder(rd_root, 'span', span_annotations_path=spans),
            lambda: _write_spans(spans, 1090),
            tmp_path,
        )

    def test_span_annotations_path_selects_another_cache(self, rd_root, tmp_path):
        rows = {}
        for name, end in (('one', 1050), ('two', 1090)):
            _write_spans(tmp_path / name, end)
            build = self._builder(rd_root, 'span', span_annotations_path=tmp_path / name)
            rows[name] = _rows(build(tmp_path / 'cache'))
        assert rows['one'] != rows['two']

    def test_shared_files_are_hashed_once(self, rd_root, tmp_path):
        """Both samples use the same ladder."""
        ds = self._builder(rd_root, 'DTH')(tmp_path / 'cache')
        paths = [source['path'] for source in read_fingerprint(ds._cache_dir)['sources']]
        assert any('Ladder_G03_21' in path for path in paths)
        assert len(paths) == len(set(paths))
