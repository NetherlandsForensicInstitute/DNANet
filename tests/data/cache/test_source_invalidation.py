"""Editing any file the labels or panels came from must rebuild the cache.

Each test edits one source, loads the dataset again and compares the stored
labels with a build from scratch in another cache directory.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import openpyxl

from tests.conftest import RD_DIR, PROVEDIT_DIR
from dnanet.core.constants import LabelCategory
from dnanet.data.strategies import (
    NFIRnDStrategy,
    ProvedItStrategy,
    GlobalFilerStrategy,
    PowerPlexFusion6CStrategy,
)
from dnanet.data.hid_dataset import HIDDataset
from dnanet.data.cache.fingerprint import read_fingerprint
from dnanet.data.strategies.datasets.nfi_casework import NFICaseStrategy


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


class ExternalStrategy(ProvedItStrategy):
    """External strategy that does not report annotation files."""

    def annotation_source_files(self, root_path):
        return super(ProvedItStrategy, self).annotation_source_files(root_path)


class TestProvedIt:
    @pytest.fixture
    def root(self, tmp_path) -> Path:
        return Path(shutil.copytree(PROVEDIT_DIR, tmp_path / 'data'))

    @staticmethod
    def _builder(root: Path, strategy=ProvedItStrategy):
        return lambda cache_dir: HIDDataset(
            root=root,
            cache_dir=cache_dir,
            scaling_strategy=GlobalFilerStrategy(),
            dataset_strategy=strategy(),
        )

    def test_known_genotypes(self, root, tmp_path):
        def edit():
            (path,) = root.glob('*Known Genotypes*')
            workbook = openpyxl.open(path)
            sheet = workbook.worksheets[0]
            column = [cell.value for cell in sheet[1]].index('D3S1358') + 1
            for row in range(2, sheet.max_row + 1):
                sheet.cell(row, column).value = '12,13'
            workbook.save(path)

        _assert_edit_is_picked_up(self._builder(root), edit, tmp_path)

    def test_strategy_using_the_base_default(self, root, tmp_path):
        build = self._builder(root, ExternalStrategy)
        assert _rows(build(tmp_path / 'cache')) == _rows(build(tmp_path / 'cache'))


class TestCasework:
    @pytest.fixture
    def root(self, tmp_path, monkeypatch) -> Path:
        monkeypatch.setattr(NFICaseStrategy, '_CACHE_DIR', tmp_path / 'collect-cache')
        root = tmp_path / 'data'
        (root / 'hids').mkdir(parents=True)
        (root / 'annotations').mkdir()
        hids = RD_DIR / 'Raw data .HID files'
        shutil.copy(hids / '1A2_A01_01.hid', root / 'hids' / 'RUN1_a_01.hid')
        shutil.copy(hids / '1A2_E01_13.hid', root / 'hids' / 'RUN2_b_01.hid')
        shutil.copy(hids / 'Ladder_G03_21.hid', root / 'hids')

        report = RD_DIR / 'txt_annotations_2024' / 'Dataset 1 DTH_AlleleReport.txt'
        header, *lines = report.read_text().splitlines(keepends=True)
        for run, sample in (('RUN1', '1_11148_1A2'), ('RUN2', '3_10196_1A2')):
            calls = [line for line in lines if line.startswith(f'{sample}\t')]
            (root / 'annotations' / f'{run}_report.txt').write_text(header + ''.join(calls))
        (root / 'runid_type.csv').write_text('RUN1,AT\nRUN2,LT\n')
        return root

    @staticmethod
    def _builder(root: Path, *args, **kwargs):
        return lambda cache_dir: HIDDataset(
            root=root,
            cache_dir=cache_dir,
            scaling_strategy=PowerPlexFusion6CStrategy(),
            dataset_strategy=NFICaseStrategy(*args, **kwargs),
        )

    @staticmethod
    def _check(build, edit, tmp_path, monkeypatch):
        """Like ``_assert_edit_is_picked_up``, with a truly fresh reference build."""
        before = _rows(build(tmp_path / 'cache'))
        edit()
        after = _rows(build(tmp_path / 'cache'))
        monkeypatch.setattr(NFICaseStrategy, '_CACHE_DIR', tmp_path / 'fresh-collect-cache')
        assert after != before
        assert after == _rows(build(tmp_path / 'fresh'))

    def test_annotation_file(self, root, tmp_path, monkeypatch):
        report = root / 'annotations' / 'RUN1_report.txt'

        def edit():
            lines = report.read_text().splitlines(keepends=True)
            report.write_text(''.join(line for line in lines if 'FGA' not in line))

        self._check(self._builder(root, 'ATLT'), edit, tmp_path, monkeypatch)

    def test_added_annotation_file(self, root, tmp_path, monkeypatch):
        report = root / 'annotations' / 'RUN2_report.txt'
        content = report.read_text()
        report.unlink()
        self._check(
            self._builder(root, 'ATLT'), lambda: report.write_text(content), tmp_path, monkeypatch
        )

    def test_runid_type(self, root, tmp_path, monkeypatch):
        self._check(
            self._builder(root, 'AT'),
            lambda: (root / 'runid_type.csv').write_text('RUN1,LT\nRUN2,AT\n'),
            tmp_path,
            monkeypatch,
        )

    def test_exclude_file(self, root, tmp_path, monkeypatch):
        exclude = tmp_path / 'exclude.txt'
        exclude.write_text('RUN1_a_01\n')
        self._check(
            self._builder(root, 'ATLT', exclude_path=str(exclude)),
            lambda: exclude.write_text('RUN2_b_01\n'),
            tmp_path,
            monkeypatch,
        )

    @pytest.mark.parametrize('elsewhere', [True, False])
    def test_span_annotations(self, root, tmp_path, monkeypatch, elsewhere):
        spans = tmp_path / 'my_spans' if elsewhere else root / 'span_annotations'

        def write(end: int) -> None:
            _write_spans(spans, end)
            path = spans / 'spans.csv'
            text = path.read_text().replace('1A2_A01_01', 'RUN1_a_01')
            path.write_text(text.replace('1A2_E01_13', 'RUN2_b_01'))

        write(1050)
        self._check(
            self._builder(root, 'span', span_annotations_path=str(spans) if elsewhere else None),
            lambda: write(1090),
            tmp_path,
            monkeypatch,
        )

    def test_unchanged_files_are_not_parsed_again(self, root, monkeypatch):
        scaling = PowerPlexFusion6CStrategy()
        first = list(NFICaseStrategy('ATLT').collect_dataset_files(root, scaling))

        def fail(*args, **kwargs):
            raise AssertionError('annotations parsed again')

        monkeypatch.setattr(NFICaseStrategy, '_collect_dataset_files_uncached', fail)
        assert list(NFICaseStrategy('ATLT').collect_dataset_files(root, scaling)) == first

    def test_subfolder_selection_order_does_not_matter(self):
        folders = [f'folder_{i}' for i in range(8)]
        forward = NFICaseStrategy(subfolder_selection=folders).cache_signature()
        backward = NFICaseStrategy(subfolder_selection=folders[::-1] * 2).cache_signature()
        assert forward['subfolder_selection'] == backward['subfolder_selection'] == folders
