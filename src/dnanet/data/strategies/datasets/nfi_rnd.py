"""NFI R&D dataset strategy.

Handles the NFI Research & Development dataset conventions:
- File naming: ``{NOC}{batch}{contributors}_{well}_{rep}.hid``
  e.g. ``1A2_A01_01.hid`` means NOC=2, batch=A, contributors=1A2
- Ladders: filenames starting with ``ladder_`` (case-insensitive)
- Controls: ``blanco``, ``pocon``, ``controle``, or filenames starting with ``A``
- Annotations: Tab-separated TXT files (AlleleReport format), one per injection
"""

from __future__ import annotations

import os
import re
import csv
import warnings
from typing import TYPE_CHECKING, Dict, List, Tuple, Iterable, Generator
from pathlib import Path
from itertools import groupby

from loguru import logger
from torch.utils.data import Subset
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    train_test_split,
)

from dnanet.core import LabelCategory
from dnanet.core.allele import Allele
from dnanet.core.marker import Marker
from dnanet.core.annotation import Annotation, AlleleAnnotation
from dnanet.data.strategies.datasets.dataset import DatasetStrategy


if TYPE_CHECKING:
    import io

    from dnanet.core.types import PathLike
    from dnanet.data.strategies import ScalingStrategy
    from dnanet.data.hid_dataset import HIDDataset
    from dnanet.data.strategies.datasets.dataset import FileCategory


class NFIRnDStrategy(DatasetStrategy):
    """Strategy for the NFI R&D mixture dataset."""

    # Deprecated: pass ``read_annotation_heights=True`` to the constructor instead.
    # Still honoured as the default for subclasses that set it.
    READ_ANNOTATION_HEIGHTS: bool = False
    # R&D filename pattern: digit + letter + digit (e.g. "1A2")
    _RD_PREFIX_RE = re.compile(r'^\d[A-F]\d')

    _DONORS_PER_DATASET_NR = {
        '1': ['A', 'B', 'C', 'D', 'E'],
        '2': ['F', 'G', 'H', 'I', 'J'],
        '3': ['K', 'L', 'M', 'N', 'O'],
        '4': ['P', 'Q', 'R', 'S', 'T'],
        '5': ['U', 'V', 'W', 'X', 'Y'],
        '6': ['Z', 'AA', 'AB', 'AC', 'AD'],
    }

    def __init__(
        self,
        annotation_type: str,
        span_annotations_path: PathLike | None = None,
        read_annotation_heights: bool | None = None,
    ):
        """Initialize the NFI R&D dataset strategy.

        Args:
            annotation_type: The type of annotation to use.
            span_annotations_path: The path to the span annotations. When None, defaults to data_path/span_annotations
            read_annotation_heights: Parse the analyst allele heights from the
                DTH/DTL AlleleReports; other annotation types have no heights.
                Part of the cache signature. Defaults to False, or to the
                deprecated ``READ_ANNOTATION_HEIGHTS`` of a subclass.

        Available annotation types:
        - ground_truth: use ground truth annotations (allele annotation)
        - DTH: use analyst annotations with "high" analytical threshold (allele annotation)
        - DTL: use analyst annotations with low analytical threshold (allele annotation)
        - span: use analyst span annotations (scanpoint annotation)
        """
        self.annotation_type = annotation_type
        self._span_annotations_path = span_annotations_path
        self._read_annotation_heights = read_annotation_heights
        self._annotation_source_files: list[Path] = []

        if read_annotation_heights is None and self.READ_ANNOTATION_HEIGHTS:
            warnings.warn(
                'READ_ANNOTATION_HEIGHTS is deprecated; pass read_annotation_heights=True '
                f'to {type(self).__name__} instead.',
                DeprecationWarning,
                stacklevel=2,
            )

        assert annotation_type in ['DTH', 'DTL', 'ground_truth', 'span'], (
            f'Invalid annotation type: {annotation_type}'
        )

    @property
    def read_annotation_heights(self) -> bool:
        """Whether analyst allele heights are parsed from the AlleleReports."""
        if self._read_annotation_heights is None:
            return self.READ_ANNOTATION_HEIGHTS
        return self._read_annotation_heights

    def cache_signature(self) -> dict:
        return {
            'class': self.__class__.__name__,
            'annotation_type': self.annotation_type,
            'span_annotations_path': (
                str(self._span_annotations_path) if self._span_annotations_path else None
            ),
            'read_annotation_heights': self.read_annotation_heights,
        }

    def annotation_source_files(self, root_path: PathLike) -> list[Path]:
        """Annotation/reference/mapping files read during collection.

        Recorded by :meth:`collect_dataset_files`; HIDDataset hashes them so
        that edited label files invalidate a stale cache.
        """
        return self._annotation_source_files

    def collect_dataset_files(
        self, root_path: PathLike, scaling_strategy: ScalingStrategy, **kwargs
    ) -> Generator[Tuple[Path, Annotation | None, Path | None]]:
        """Collect the dataset files for this specific dataset strategy.

        Creates a generator that yields paths to HIDImage's, Annotations (optional),
        and corresponding Ladder file (optional).

        Args:
            root_path: The path to the root of this dataset
            scaling_strategy: The scaling strategy to use for the annotations.
            **kwargs: Additional dataset collection options; currently unused.
        """
        path = Path(root_path)

        # One tree walk collects every file pattern this strategy reads, so
        # large roots are traversed once instead of once per pattern.
        hid_files: list[Path] = []
        hid_to_ladder_path: list[Path] = []
        analyst_sources: list[Path] = []  # AlleleReports + hid_to_annotation maps
        for file in path.rglob('*'):
            name = file.name
            if name.endswith('.hid'):
                hid_files.append(file)
            elif 'best_ladder_paths' in name:
                hid_to_ladder_path.append(file)
            elif name.endswith('AlleleReport.txt') or 'hid_to_annotation' in name:
                analyst_sources.append(file)

        if not hid_to_ladder_path:
            raise ValueError('Path does not contain the necessary ladder mapping files ladder')

        # Record every non-HID source this collection reads, so the cache
        # fingerprint can invalidate when labels or mappings change.
        source_files: list[Path] = list(hid_to_ladder_path)
        hid_file_samples = list(
            filter(lambda x: self.categorize_file(x.name) == 'sample', hid_files)
        )

        # load and parse annotations
        match self.annotation_type:
            case 'DTH' | 'DTL':
                hid_to_annotation = self._parse_analyst_annotation(
                    path,
                    self.annotation_type,
                    scaling_strategy,
                    read_annotation_heights=self.read_annotation_heights,
                )
                source_files.extend(analyst_sources)
            case 'ground_truth':
                hid_to_annotation = self._parse_ground_truth_annotations(
                    path, hid_file_samples, scaling_strategy
                )
                # Mirror the reference files _parse_ground_truth_annotations
                # reads: one donor CSV per sample prefix.
                source_files.extend(
                    sorted(
                        {
                            path / 'References' / f'{stem}.csv'
                            for hid in hid_file_samples
                            for stem in self._reference_file_stems_for_prefix(
                                self.get_sample_id(hid.stem)
                            )
                        }
                    )
                )
            case 'span':
                if self._span_annotations_path is None:
                    span_annotations_path = path / 'span_annotations'
                else:
                    span_annotations_path = Path(self._span_annotations_path)
                hid_to_annotation = self._parse_span_annotation(
                    span_annotations_path, scaling_strategy
                )
                source_files.extend(sorted(span_annotations_path.rglob('*.csv')))
            case _:
                raise ValueError(f'Invalid annotation type: {self.annotation_type}')

        self._annotation_source_files = source_files

        # Hid to Ladder mapping
        _, htl_values = self._read_csv_file(hid_to_ladder_path[0])
        hid_to_ladder = {hid: path / ladder for hid, ladder in htl_values}

        # collect all files
        for hid_file in hid_file_samples:
            yield (
                hid_file,
                hid_to_annotation.get(str(hid_file.stem)),
                hid_to_ladder.get(hid_file.stem),
            )

    @classmethod
    def _parse_analyst_annotation(
        cls,
        path: Path,
        annotation_type: str,
        scaling_strategy: ScalingStrategy,
        read_annotation_heights: bool = False,
    ) -> dict[str, AlleleAnnotation | None]:
        """Parse analyst-call annotations and map them back to HID files.

        Analyst annotations are stored as AlleleReport text files. The dataset
        also contains a HID-to-annotation mapping CSV whose DTH/DTL column
        identifies which parsed AlleleReport sample belongs to each HID file.
        """
        hid_to_annotation_path = list(path.rglob('*hid_to_annotation*'))

        # Only pass the option when it differs from the class default, so that
        # subclasses overriding parse_annotations(source, scaling) keep working.
        options = (
            {}
            if read_annotation_heights == cls.READ_ANNOTATION_HEIGHTS
            else {'read_annotation_heights': read_annotation_heights}
        )

        annotation_txt_files = list(path.rglob('*AlleleReport.txt'))
        annotation_name_to_annotation: Dict[str, AlleleAnnotation] = {}
        for txt_file in annotation_txt_files:
            _annotation = cls.parse_annotations(txt_file, scaling_strategy, **options)

            if _annotation:
                annotation_name_to_annotation.update(_annotation)

        # HID to Annotation mapping
        hta_header, hta_values = cls._read_csv_file(hid_to_annotation_path[0])
        analysis_threshold_type_column = [
            i for i, head in enumerate(hta_header) if annotation_type in head
        ]
        if len(analysis_threshold_type_column) != 1:
            raise RuntimeError(
                f'Could not infer the analysis threshold type column for annotation mapping: {hta_header}'
            )
        hid_to_annotation = dict(
            [
                (
                    v[0].replace('.hid', ''),
                    annotation_name_to_annotation.get(v[analysis_threshold_type_column[0]]),
                )
                for v in hta_values
            ]
        )
        return hid_to_annotation

    @classmethod
    def _parse_ground_truth_annotations(
        cls, path: Path, hid_files: List[Path], scaling_strategy: ScalingStrategy
    ) -> dict[str, AlleleAnnotation]:
        """Parse ground-truth donor references for the requested HID files.

        NFI R&D ground truth is stored as one CSV per donor in the
        ``References`` directory. Multiple HID files can be technical
        replicates of the same mixture prefix, so this parser caches both
        donor-level annotations and fully merged prefix-level annotations.

        Donor annotations are merged with ``AlleleAnnotation.__add__`` so the
        shared marker/allele merge semantics stay in one place.
        """
        marker_to_dye = scaling_strategy.marker_name_to_dye_idx()
        donor_annotation_cache: Dict[str, AlleleAnnotation] = {}
        prefix_annotation_cache: Dict[str, AlleleAnnotation] = {}
        annotation_dict: Dict[str, AlleleAnnotation] = {}

        for hid_file in hid_files:
            prefix = cls.get_sample_id(hid_file.stem)  # take '1A2'
            if prefix not in prefix_annotation_cache:
                prefix_annotation_cache[prefix] = cls._build_ground_truth_annotation(
                    path,
                    cls._reference_file_stems_for_prefix(prefix),
                    marker_to_dye,
                    donor_annotation_cache,
                )

            annotation_dict[hid_file.stem] = prefix_annotation_cache[prefix]

        return annotation_dict

    @classmethod
    def _reference_file_stems_for_prefix(cls, prefix: str) -> List[str]:
        """Return donor reference file stems for an NFI R&D sample prefix.

        For example, prefix ``1A2`` uses the first two donor references from
        mixture dataset 1, resulting in ``["1A", "1B"]``.
        """
        dataset_nr, nr_donors = prefix[0], int(prefix[2])
        return [
            f'{dataset_nr}{letter}' for letter in cls._DONORS_PER_DATASET_NR[dataset_nr][:nr_donors]
        ]

    @classmethod
    def _build_ground_truth_annotation(
        cls,
        path: Path,
        file_stems: List[str],
        marker_to_dye: dict[str, int],
        donor_annotation_cache: Dict[str, AlleleAnnotation],
    ) -> AlleleAnnotation:
        """Build one mixture annotation from donor reference file stems.

        Donor annotations are loaded through ``_read_reference_profile`` at
        most once per ``_parse_ground_truth_annotations`` call and then reused
        from ``donor_annotation_cache``.
        """
        annotation: AlleleAnnotation | None = None

        for file_stem in file_stems:
            if file_stem not in donor_annotation_cache:
                donor_annotation_cache[file_stem] = cls._read_reference_profile(
                    path / 'References' / f'{file_stem}.csv',
                    marker_to_dye,
                )

            donor_annotation = donor_annotation_cache[file_stem]
            annotation = donor_annotation if annotation is None else annotation + donor_annotation

        if annotation is None:
            raise ValueError(f'Could not build ground truth annotation from {file_stems=}')
        return annotation

    @classmethod
    def _read_reference_profile(
        cls,
        reference_profiles_path: Path,
        marker_to_dye: dict[str, int],
    ) -> AlleleAnnotation:
        """Read a single donor reference CSV as an ``AlleleAnnotation``.

        Each CSV row contains one marker with two allele columns. Rows are
        converted immediately to one-marker annotations and merged via
        ``AlleleAnnotation.__add__`` .
        """
        annotation: AlleleAnnotation | None = None

        with open(reference_profiles_path, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter=';')
            for row in reader:
                marker_name = row['Marker']
                row_annotation = AlleleAnnotation(
                    [
                        Marker(
                            name=marker_name,
                            dye_row=marker_to_dye[marker_name],
                            alleles=frozenset(
                                Allele(name=allele) for allele in (row['Allele1'], row['Allele2'])
                            ),
                        )
                    ]
                )
                annotation = row_annotation if annotation is None else annotation + row_annotation

        return annotation or AlleleAnnotation([])

    @classmethod
    def categorize_file(cls, file_name: str) -> FileCategory:
        r"""Classify based on NFI R&D naming conventions.

        - Ladders start with ``ladder_``
        - Controls contain ``blanco``, ``pocon``, ``controle``, or start with ``A``
        - Samples match the ``\\d[A-F]\\d`` prefix pattern
        """
        lower = file_name.lower()
        stem = Path(file_name).stem

        if lower.startswith('ladder') or 'ladder' in lower:
            return 'ladder'
        if 'blanco' in lower or 'pocon' in lower or 'controle' in lower:
            return 'control'
        if file_name.startswith('A'):
            return 'control'
        if cls._RD_PREFIX_RE.match(stem):
            return 'sample'
        return 'unknown'

    @classmethod
    def get_number_of_contributors(cls, file_name: str) -> int:
        """Extract NOC from R&D filename: ``1A2`` → ``"2p"``."""
        stem = Path(file_name).stem
        if cls._RD_PREFIX_RE.match(stem):
            return int(stem[2])
        raise ValueError(f'Could not extract NoC from filename: {file_name}')

    @classmethod
    def get_sample_id(cls, file_name: str) -> str:
        """Extract profile prefix: ``1A2_A01_01.hid`` → ``"1A2"``."""
        stem = Path(file_name).stem
        if cls._RD_PREFIX_RE.match(stem):
            return stem.split('_')[0]
        raise ValueError(f'Cannot extract sample ID from R&D filename: {file_name}')

    @classmethod
    def get_leakage_group(cls, file_name: str) -> str:
        """Group by mixture dataset, as all its mixtures share the same donors."""
        return f'Mixture dataset {cls.get_sample_id(file_name)[0]}'

    @classmethod
    def find_annotation_file(cls, sample_path: Path, annotation_dir: Path) -> Path | None:
        """Find the TXT annotation file that contains this sample.

        R&D annotations are stored as ``{injection_name}.txt`` files,
        typically in the same directory structure as the HID files.
        """
        # The annotation file lives alongside the sample's injection directory
        injection_dir = sample_path.parent
        txt_files = list(annotation_dir.glob('*.txt'))
        if not txt_files:
            txt_files = list(injection_dir.glob('*.txt'))
        return txt_files[0] if txt_files else None

    @classmethod
    def find_ladder_for_sample(
        cls, sample_path: Path, ladder_mapping: dict[str, Path] | None = None
    ) -> Path | None:
        """Find the ladder for an R&D sample.

        Uses the pre-built mapping (from ``best_ladder_paths_DTH.csv``)
        if provided, otherwise looks in the same injection directory.
        """
        stem = sample_path.stem
        if ladder_mapping and stem in ladder_mapping:
            return ladder_mapping[stem]

        # Fallback: look for ladder files in the same directory
        parent = sample_path.parent
        ladders = [f for f in parent.glob('*.hid') if 'ladder' in f.name.lower()]
        return ladders[0] if ladders else None

    @staticmethod
    def load_ladder_mapping(csv_path: Path) -> dict[str, Path]:
        """Load a sample→ladder mapping from ``best_ladder_paths_DTH.csv``.

        Returns:
            Dict mapping sample stems to ladder paths.
        """
        mapping = {}
        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                mapping[row['image_path']] = Path(row['ladder_path'])
        return mapping

    @classmethod
    def parse_annotations(
        cls,
        annotation_source: PathLike,
        scaling_strategy: ScalingStrategy,
        read_annotation_heights: bool | None = None,
    ) -> Dict[str, AlleleAnnotation]:
        """Parse manually called alleles from an annotation text file.

        The annotation file may contain calls for multiple samples. This function
        finds the rows matching ``sample_name`` and returns the parsed markers.

        Args:
            annotation_source: Path to the annotation CSV/TSV/TXT file.
            scaling_strategy: The scaling strategy to use for the annotations.
            read_annotation_heights: Parse analyst allele heights when the
                file carries Height columns. ``None`` uses the class default.

        Returns:
            List of Markers with their alleles, or ``None`` if not found.
        """
        if read_annotation_heights is None:
            read_annotation_heights = cls.READ_ANNOTATION_HEIGHTS

        if os.stat(annotation_source).st_size == 0:
            logger.debug('Skipping empty annotation file: {}', annotation_source)
            return {}

        annotation_mapping: Dict[str, AlleleAnnotation] = {}
        with open(annotation_source, 'r') as f:
            header_result = cls._parse_csv_header(f)
            if header_result is None:
                return {}
            delimiter, allele_cols, height_cols = header_result

            reader = csv.reader(f, delimiter=delimiter)
            filtered = (row for row in reader if row)  # skips empty lines
            for sample, rows in groupby(filtered, lambda row: row[0]):
                sample_annotation = cls._parse_sample_annotations(
                    rows,
                    allele_cols,
                    height_cols,
                    scaling_strategy,
                    read_annotation_heights=read_annotation_heights,
                )
                annotation_mapping[sample] = AlleleAnnotation(sample_annotation)

        return annotation_mapping

    @classmethod
    def _parse_sample_annotations(
        cls,
        rows,
        allele_cols: Iterable[int],
        height_cols: Iterable[int],
        scaling_strategy: ScalingStrategy,
        read_annotation_heights: bool = False,
    ) -> list[Marker]:
        """Parse annotation rows for a single sample into Markers."""
        markers: list[Marker] = []

        marker_2_dye = scaling_strategy.marker_name_to_dye_idx()
        for row in rows:
            marker_name = row[1]
            dye_row = marker_2_dye.get(marker_name)
            if dye_row is None:
                continue

            alleles = frozenset(
                Allele(
                    name=allele_name,
                    height=float(row[height_col]) if read_annotation_heights else None,
                )
                for allele_col, height_col in zip(allele_cols, height_cols, strict=True)
                if (allele_name := row[allele_col].strip('OB_'))
            )
            markers.append(Marker(name=marker_name, dye_row=dye_row, alleles=alleles))

        return markers

    @classmethod
    def _parse_csv_header(cls, file: io.TextIOWrapper) -> tuple[str, list[int], list[int]] | None:
        """Detect delimiter and locate Allele/Height columns in the header."""
        header = next(file)

        for delimiter in [',', ';', '\t']:
            columns = header.split(delimiter)
            allele_cols = [i for i, col in enumerate(columns) if col.startswith('Allele')]
            if allele_cols:
                height_cols = [i for i, col in enumerate(columns) if col.startswith('Height')]
                return delimiter, allele_cols, height_cols
        logger.trace(f'Could not parse Annotation header for: {file.name}')
        return None

    @classmethod
    def _read_csv_file(cls, csv_file: str | Path) -> Tuple[List[str], List[List[str]]]:
        """Read a csv file with a header row.

        Args:
            csv_file: The path to the csv file to be read

        Returns:
            Tuple with the header row and (filtered on empty) value rows.
        """
        with open(csv_file, 'r') as htap:
            reader = csv.reader(htap)
            rows = list(reader)
        headers, values = rows[0], filter(lambda r: len(r) > 0, rows[1:])
        return headers, list(values)

    def get_annotation_classes(self) -> list[str]:
        """Return the annotation class labels produced by this strategy."""
        if self.annotation_type == 'span':
            return LabelCategory.label_names()
        return ['noise', 'allele']

    @classmethod
    def _split(
        cls,
        dataset: HIDDataset,
        fraction: float | None = None,
        seed: int | None = None,
        k_folds: int | None = None,
        stratify_noc: bool = False,
        genotype_aware: bool = True,
        test_fraction: float = 0.0,
        **kwargs,
    ):
        """Replica-aware split that keeps sample prefixes together and balances NoC.

        Possible options are:
        1. Simple fractional split (2-way or 3-way with test_fraction)
        2. K-Fold split
        3. Above splits with optional:
            - Replica's grouped (to prevent data-leakage)
            - Number of Contributors balanced over splits
        """
        # TODO: If genotype-aware splitting is true, we can only have 3 or 6 folds since we have 6 mixture datasets
        match (fraction, k_folds):
            case (float(), None) if 0 < fraction < 1:
                return cls._fractional_split(
                    dataset, fraction, seed, stratify_noc, genotype_aware, test_fraction
                )
            case (None, int()) if 2 <= k_folds <= 6:
                if test_fraction > 0.0:
                    raise ValueError('test_fraction is not supported with k-fold splitting')
                if k_folds not in (2, 3, 6):
                    logger.warning(
                        f'Splitting the NFI R&D into {k_folds} folds results in uneven splits (2, 3, or 6 will)'
                    )
                return cls._kfold_split(dataset, k_folds, seed, stratify_noc, genotype_aware)
            case _:
                raise ValueError(
                    f'Provide either a fraction in (0, 1) or 2 <= k_folds <= 6, not both. Got {fraction=}, {k_folds=}'
                )

    # -- Fractional splitting ------
    @classmethod
    def _fractional_split(
        cls,
        dataset: HIDDataset,
        fraction: float,
        seed: int | None,
        stratify_noc: bool,
        genotype_aware: bool,
        test_fraction: float = 0.0,
    ) -> Tuple[Subset, Subset] | Tuple[Subset, Subset, Subset]:
        if genotype_aware:
            if stratify_noc:
                logger.warning(
                    '`stratify_noc` is set to True but cannot be combined with `genotype_aware`'
                )

            group_names, group_indices = cls._get_mixture_dataset_groups(dataset)

            # Split group positions, so the log can name the mixture datasets.
            groups = range(len(group_indices))

            def indices_of(split: list[int]) -> list[int]:
                return [i for g in split for i in group_indices[g]]

            def names_of(split: list[int]) -> list[str]:
                return sorted(group_names[g] for g in split)

            if test_fraction > 0.0:
                main_groups, test_groups = train_test_split(
                    groups,
                    train_size=1.0 - test_fraction,
                    random_state=seed,
                    stratify=None,
                )
                adjusted_fraction = fraction / (1.0 - test_fraction)
                train_groups, val_groups = train_test_split(
                    main_groups,
                    train_size=adjusted_fraction,
                    random_state=seed,
                    stratify=None,
                )
                train_idx = indices_of(train_groups)
                val_idx = indices_of(val_groups)
                test_idx = indices_of(test_groups)
                logger.info(
                    f'Fractional 3-way split | {fraction:.0%} train / '
                    f'{1 - fraction - test_fraction:.0%} val / {test_fraction:.0%} test | '
                    'Genotype aware | '
                    f'train: {names_of(train_groups)}, '
                    f'val: {names_of(val_groups)}, '
                    f'test: {names_of(test_groups)}'
                )
                return (
                    Subset(dataset, train_idx),
                    Subset(dataset, val_idx),
                    Subset(dataset, test_idx),
                )

            train_groups, val_groups = train_test_split(
                groups, train_size=fraction, random_state=seed, stratify=None
            )
            train_idx = indices_of(train_groups)
            val_idx = indices_of(val_groups)

            actual_fraction = len(train_idx) / (len(train_idx) + len(val_idx))

            logger.info(
                f'Fractional split | {fraction:.0%} train (actual {actual_fraction:.1%}) | '
                'Genotype aware | '
                f'train: {names_of(train_groups)}, '
                f'val: {names_of(val_groups)}'
            )

        else:
            indices = list(range(len(dataset.images)))
            nocs = [
                cls.get_number_of_contributors(file_name=img.path.stem) for img in dataset.images
            ]

            if test_fraction > 0.0:
                main_idx, test_idx = train_test_split(
                    indices,
                    train_size=1.0 - test_fraction,
                    random_state=seed,
                    stratify=nocs if stratify_noc else None,
                )
                adjusted_fraction = fraction / (1.0 - test_fraction)
                main_nocs = [nocs[i] for i in main_idx] if stratify_noc else None
                train_idx, val_idx = train_test_split(
                    main_idx,
                    train_size=adjusted_fraction,
                    random_state=seed,
                    stratify=main_nocs,
                )
                logger.info(
                    f'Fractional 3-way split | {fraction:.0%} train / '
                    f'{1 - fraction - test_fraction:.0%} val / {test_fraction:.0%} test | '
                    f'stratify={"noc" if stratify_noc else "none"}'
                )
                return (
                    Subset(dataset, train_idx),
                    Subset(dataset, val_idx),
                    Subset(dataset, test_idx),
                )

            logger.info(
                f'Fractional split | {fraction:.0%} train | stratify={"noc" if stratify_noc else "none"}'
            )
            train_idx, val_idx = train_test_split(
                indices,
                train_size=fraction,
                random_state=seed,
                stratify=nocs if stratify_noc else None,
            )
        return Subset(dataset, train_idx), Subset(dataset, val_idx)

    # -- K-Fold --------------------

    @classmethod
    def _kfold_split(
        cls,
        dataset: HIDDataset | Subset,
        k_folds: int,
        seed: int | None,
        stratify_noc: bool,
        genotype_aware: bool,
    ) -> List[Tuple[Subset, Subset]]:
        if genotype_aware:
            _, group_indices = cls._get_mixture_dataset_groups(dataset)

            splitter = KFold(n_splits=k_folds, shuffle=True, random_state=seed)
            group_range = list(range(len(group_indices)))
            logger.info(f'K-Fold split | {k_folds} folds | Genotype aware')
            return [
                (
                    Subset(dataset, [i for gi in train for i in group_indices[gi]]),
                    Subset(dataset, [i for gi in val for i in group_indices[gi]]),
                )
                for train, val in splitter.split(group_range)  # type: ignore
            ]

        underlying, idx_map = cls._unwrap(dataset)
        indices = list(range(len(idx_map)))
        sample_nocs = [
            cls.get_number_of_contributors(underlying.images[idx_map[i]].path.stem) for i in indices
        ]
        if any(n is None for n in sample_nocs) and stratify_noc:
            raise AttributeError(
                "NoC couldn't be inferred for every sample, stratify=noc not possible"
            )
        splitter = (
            StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)
            if stratify_noc
            else KFold(n_splits=k_folds, shuffle=True, random_state=seed)
        )
        logger.info(f'K-Fold split | {k_folds} folds | stratify={"noc" if stratify_noc else "none"}')
        return [
            (
                Subset(dataset, [indices[i] for i in train]),
                Subset(dataset, [indices[i] for i in val]),
            )
            for train, val in splitter.split(indices, sample_nocs if stratify_noc else indices)  # type: ignore
        ]

    # -- Splitting helpers ---------
    @classmethod
    def _get_mixture_dataset_groups(
        cls, dataset: HIDDataset | Subset
    ) -> Tuple[List[str], List[List[int]]]:
        """Return (group_names, group_index_lists) where each group is a mixture dataset."""
        underlying, idx_map = cls._unwrap(dataset)
        group_map: Dict[str, List[int]] = {}
        mixture_folder_pattern = re.compile(r'Mixture dataset \d')
        for local_i, global_i in enumerate(idx_map):
            img = underlying.images[global_i]
            group_key = mixture_folder_pattern.search(str(img.path.absolute()))
            if group_key is None:
                raise ValueError(
                    f'Failed to retrieve mixture dataset group key from: {img.path.absolute()}'
                )
            group_map.setdefault(group_key.group(), []).append(local_i)

        group_names = list(group_map.keys())
        group_indices = [group_map[name] for name in group_names]
        return group_names, group_indices
