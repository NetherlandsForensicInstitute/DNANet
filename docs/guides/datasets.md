# Datasets

DNANet supports loading forensic DNA profiles from HID files produced by
capillary electrophoresis instruments (e.g., Applied Biosystems 3500).

## Supported Datasets

### NFI R&D Dataset (`data=dnanet_rd`)

The Netherlands Forensic Institute Research & Development dataset contains
mixture profiles from 2 to 5 contributors, amplified with the PowerPlex
Fusion 6C (PPF6C) kit.

Available on [Hugging Face](https://huggingface.co/datasets/NetherlandsForensicInstitute/DNANet_2p5pMixture_PPF6C_2024)
and downloaded automatically when missing; see [Installation](installation.md#data-setup).

**Statistics:**
- 350 sample HID files (87×2p, 87×3p, 88×4p, 86×5p contributors)
- 72 ladder files
- 6 mixture dataset directories (different electrophoresis runs)
- Annotation format: AlleleReport TXT files (tab-separated)
- Size standard: WEN ILS (19 peaks)

**Required files:**

| File | Description |
|------|-------------|
| `Raw data .HID files/` | Root directory with HID files |
| `txt_annotations_2024/` | AlleleReport TXT annotation files |
| `2p_5p_hid_to_annotation.csv` | Maps HID filenames → annotation names |
| `best_ladder_paths_DTH.csv` | Maps samples → best ladder file |
| `ladder_alleles.csv` | Expected ladder alleles per marker |

**Annotation pipeline:**
1. CSV maps each HID stem to an annotation name in the AlleleReport file
2. Called alleles are parsed from the AlleleReport (marker → allele list)
3. Alleles are mapped to pixel positions using the base-pair scaler
4. Binary segmentation masks are built from allele bin ranges
5. Optionally, masks are refined by snapping to actual peak positions
   (`adjustment_of_annotations: top` or `complete`)

### PROVEDIt Dataset (`data=provedit`)

The Project on Validation of Evidence Data Interpretation Tools (PROVEDIt)
is a publicly available court validation dataset using the GlobalFiler kit.

**Statistics:**
- ~750 sample HID files across multiple injection times
- 85 ladder files
- Size standard: GeneScan 600 LIZ (34 peaks, iterative fit)

**Notes:**
- ProvedIt currently loads without allele annotations (segmentation masks
  are all-zero). Full genotype annotation loading from the XLSX file is
  planned.
- The GlobalFiler size standard parser uses an iterative shrinking fit.
  Files with poor size standard quality are still loaded with a warning
  (best-effort fit), matching the original implementation.
- Ladders are auto-discovered by matching the well prefix (e.g., sample
  `B03_RD14-...` matches ladder `B03_Ladder-GF_...` in the same
  directory).

## Data Pipeline

The data loading pipeline follows this flow:

```
HID files on disk
    │
    ▼
HIDDataset.__init__()
    ├─ receives scaling_strategy
    ├─ receives dataset_strategy
    ├─ _create_annotation_mapping()    ← CSV lookup
    ├─ _load_ladder_paths()            ← CSV lookup
    ├─ _collect_files()                ← walk + filter via strategy
    └─ _load_images()                  ← create HIDImage instances
         │
         ▼
    HIDImage._load()  (per file, lazy)
         ├─ get_peak_data(path, strategy)     ← parse HID XML
         ├─ scaling.parse_size_standard(lane)  ← validate & fit
         ├─ profile[:, rescaled_indices]       ← rescale to bp grid
         ├─ parse_called_alleles(...)          ← load annotation
         └─ _build_segmentation(...)           ← binary mask
              │
              ▼
         HIDImage(data, annotation, scaler, meta)
              │
              ▼
    adjust_annotations(method)  ← optional: snap to peaks
              │
              ▼
    TransformableDataset (list of HIDImages)
              │
              ▼
    DNANetDataModule
         ├─ split(val_fraction) → train/val
         └─ transformer/collate_fn → (x, y) tensors
              │
              ▼
         DataLoader → Lightning Trainer
```

## Data Shapes

| Stage | Shape | Description |
|-------|-------|-------------|
| Raw HID | `(num_dyes+1, ~10000)` | Raw scan points per dye |
| After rescaling | `(num_dyes, 4096)` | Uniform base-pair grid |
| Segmentation mask | `(num_dyes, 4096)` | Binary annotation |
| Torch input (x) | task-specific | Produced by the configured transformer |
| Torch target (y) | task-specific | Produced by the configured transformer |

Where `num_dyes = 5` (analysis channels; size standard excluded by default).

## Adding a New Dataset

1. **Create a dataset strategy** in `src/dnanet/data/strategies/datasets/`:

```python
class MyDatasetStrategy(DatasetStrategy):
    @classmethod
    def categorize_file(cls, file_name: str) -> FileCategory:
        # Classify as "sample", "ladder", "control", or "unknown"
        ...

    @classmethod
    def get_number_of_contributors(cls, file_name: str) -> int | None:
        # Extract NOC from filename (e.g., "2p")
        ...

    @classmethod
    def get_sample_id(cls, file_name: str) -> str:
        # Extract unique sample ID from filename
        ...

    # ... implement remaining abstract methods, including _split (see below)
```

2. **Create a config** in `conf/data/my_dataset.yaml` and point
   `dataset_strategy._target_` at the strategy class:

```yaml
name: my_dataset
dataset:
  _target_: dnanet.data.hid_dataset.HIDDataset
  root: data/my_dataset/
  scaling_strategy: ${data.scaling_strategy}
  dataset_strategy: ${data.dataset_strategy}
  include_size_standard: true  # the U-Net needs an even number of dye rows
  # Lets the selected model decide how profiles become (x, y) tensors
  transform: ${oc.select:model.data_transform_active,${oc.select:model.data_transform,null}}

scaling_strategy:
  _target_: dnanet.data.strategies.scaling.powerplex_fusion_6c.PowerPlexFusion6CStrategy
  scanpoint_resolution: 4096

dataset_strategy:
  _target_: dnanet.data.strategies.datasets.my_dataset.MyDatasetStrategy
```

3. **Run**: `dnanet task=train data=my_dataset model=unet train=segmentation`

### Splitting contract

`_split` decides which profiles end up in train, validation and test. The
framework calls it through `DatasetStrategy.split` with keyword arguments
taken from the selected `conf/splitting/` config. The strategy may live
outside the `dnanet` package; `_target_` only needs an importable class.

| Call | Arguments that select it | Return value |
|------|--------------------------|--------------|
| Train/val | `fraction`, `test_fraction=0.0` | `(train, val)` |
| Train/val/test | `fraction`, `test_fraction` above 0 | `(train, val, test)` |
| K-fold | `k_folds` | list of `(train, val)`, one per fold |
| K-fold with a test set | first `fraction` alone, then `k_folds` on the first part | `(rest, test)`, then the list of folds |

- `fraction` is the **training** fraction of the whole dataset
  (`1 - val_fraction - test_fraction`). `test_fraction` is also relative to
  the whole dataset. It is left out of the k-fold calls, so give it a default.
- `seed` is passed when the splitting config sets it. The same seed should
  give the same split, because evaluation repeats the split to recover the
  test set.
- Other keys of the splitting config are passed along too, such as
  `val_fraction`, `stratify_noc` and `genotype_aware`. Any of them can be
  absent or `None`, meaning the dataset config does not set the option.
- Always accept `**kwargs`, so that options your dataset does not support are
  ignored instead of raising a `TypeError`.
- Return `torch.utils.data.Subset` objects of the `dataset` you were given,
  with indices counting from 0 within it. In the second step of a k-fold split
  with a test set, `dataset` is itself a `Subset`; `cls._unwrap(dataset)`
  handles both cases.

A plain percentage split is valid. Stratifying by number of contributors or
keeping related profiles together is optional, but consider it when the
dataset contains replicates: a random split can put replicates of one sample
in both train and validation. A complete minimal implementation:

```python
import numpy as np
from torch.utils.data import Subset


@classmethod
def _split(cls, dataset, fraction=None, k_folds=None, seed=None, test_fraction=0.0, **kwargs):
    _, index_map = cls._unwrap(dataset)
    order = np.random.default_rng(seed).permutation(len(index_map)).tolist()

    if k_folds is not None:
        folds = [order[i::k_folds] for i in range(k_folds)]
        return [
            (Subset(dataset, [i for f in folds if f is not val for i in f]), Subset(dataset, val))
            for val in folds
        ]

    n_train = round(len(order) * fraction)
    if not test_fraction:
        return Subset(dataset, order[:n_train]), Subset(dataset, order[n_train:])

    n_test = round(len(order) * test_fraction)
    n_val = len(order) - n_train - n_test
    return (
        Subset(dataset, order[:n_train]),
        Subset(dataset, order[n_train : n_train + n_val]),
        Subset(dataset, order[n_train + n_val :]),
    )
```
