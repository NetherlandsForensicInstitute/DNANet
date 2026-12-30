"""Which source files the cache fingerprint covers."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tests.conftest import RD_DIR
from dnanet.data.strategies import (
    NFIRnDStrategy,
    PowerPlexFusion6CStrategy,
)
from dnanet.data.hid_dataset import HIDDataset
from dnanet.data.cache.fingerprint import read_fingerprint


@pytest.fixture
def rd_root(tmp_path) -> Path:
    root = Path(shutil.copytree(RD_DIR, tmp_path / 'data'))
    return root


class TestRnD:
    @staticmethod
    def _builder(root: Path, *args, **kwargs):
        return lambda cache_dir: HIDDataset(
            root=root,
            cache_dir=cache_dir,
            scaling_strategy=PowerPlexFusion6CStrategy(),
            dataset_strategy=NFIRnDStrategy(*args, **kwargs),
        )

    def test_shared_files_are_hashed_once(self, rd_root, tmp_path):
        """Both samples use the same ladder."""
        ds = self._builder(rd_root, 'DTH')(tmp_path / 'cache')
        paths = [source['path'] for source in read_fingerprint(ds._cache_dir)['sources']]
        assert any('Ladder_G03_21' in path for path in paths)
        assert len(paths) == len(set(paths))
