"""Tests for reading analyst allele heights from the AlleleReports."""

import warnings

import pytest

from tests.conftest import RD_DIR
from dnanet.data.strategies import NFIRnDStrategy, PowerPlexFusion6CStrategy


SCALING = PowerPlexFusion6CStrategy()


def _heights(strategy):
    """Allele heights per profile and marker, as collected for the dataset."""
    return {
        (path.stem, marker.name): {allele.name: allele.height for allele in marker.alleles}
        for path, annotation, _ladder in strategy.collect_dataset_files(RD_DIR, SCALING)
        for marker in annotation.data
    }


def test_heights_are_read_when_requested():
    # Values from 'Dataset 1 DTL_AlleleReport.txt'.
    assert _heights(NFIRnDStrategy('DTL', read_annotation_heights=True))[
        '1A2_A01_01', 'D3S1358'
    ] == {'14': 3950.0, '15': 8780.0, '17': 6486.0}


def test_heights_are_not_read_by_default():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        strategy = NFIRnDStrategy('DTL')
    heights = _heights(strategy)
    assert heights
    assert all(h is None for marker in heights.values() for h in marker.values())


def test_option_is_part_of_the_cache_signature():
    signatures = [
        NFIRnDStrategy('DTL', read_annotation_heights=value).cache_signature()
        for value in (False, True)
    ]
    assert signatures[0] != signatures[1]


class _LegacyFlag(NFIRnDStrategy):
    READ_ANNOTATION_HEIGHTS = True


def test_subclass_with_the_deprecated_class_attribute_still_gets_heights():
    with pytest.warns(DeprecationWarning, match='read_annotation_heights=True'):
        strategy = _LegacyFlag('DTL')
    assert _heights(strategy)['1A2_A01_01', 'D3S1358']['14'] == 3950.0
    assert strategy.cache_signature()['read_annotation_heights'] is True


def test_constructor_argument_overrules_the_class_attribute():
    heights = _heights(_LegacyFlag('DTL', read_annotation_heights=False))
    assert heights['1A2_A01_01', 'D3S1358']['14'] is None


def test_subclass_overriding_parse_annotations_with_two_arguments_keeps_working():
    class External(NFIRnDStrategy):
        @classmethod
        def parse_annotations(cls, annotation_source, scaling_strategy):
            return super().parse_annotations(annotation_source, scaling_strategy)

    class ExternalWithFlag(External):
        READ_ANNOTATION_HEIGHTS = True

    assert _heights(External('DTL'))['1A2_A01_01', 'D3S1358']['14'] is None
    with pytest.warns(DeprecationWarning):
        strategy = ExternalWithFlag('DTL')
    assert _heights(strategy)['1A2_A01_01', 'D3S1358']['14'] == 3950.0
