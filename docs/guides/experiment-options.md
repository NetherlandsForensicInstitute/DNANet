# Experiment Options

These options change how a model is trained or tested. Their defaults reproduce the
behaviour of the released models. All of them can be set on the command line or in a
config file; see [Configuration](configuration.md) for how overrides work.

| Option | Default | Purpose |
|--------|---------|---------|
| `data.test_set` | `null` | Hold out named files or folders as the test set |
| `data.dataset.baseline_method` | `superior` | Baseline subtraction of the signal |
| `data.dataset.annotation_peak_threshold` | `0` | Lowest peak that keeps a label |
| `data.dataset.dataset_strategy.read_annotation_heights` | `false` | Read allele heights from analyst reports |
| `model.data_transform.log_scale`, `.max_rfu` | `false`, `null` | Scale the model input |
| `model.loss.ignore_index` | `null` | Leave masked positions out of the loss and metrics |
| `train.data_module.train_transform` | not set | Augment the training items only |

`baseline_method`, `annotation_peak_threshold` and `read_annotation_heights` are part of
the cache key: changing one builds a new cache.

With `data=peaks_rd`, the dataset options are found under `data.hid`, for example
`data.hid.dataset.baseline_method`. With `data=concat`, they are set per dataset, under
`data.dataset_1` and `data.dataset_2`.

## Fixed test set

With `splitting=train_val_test`, the test set is a random draw that depends on the seed.
`test_set` names the files or folders to hold out instead, with either `splitting=train_val`
or `splitting=train_val_test`:

```bash
dnanet task=train data=dnanet_rd 'data.test_set=["Mixture dataset 6"]'
```

An entry is one of the following, where only the path below the dataset's `root` counts:

- a file name, with or without extension: `1A2_A01_01`
- a folder name: `Mixture dataset 6`
- a path to a file or folder: `Raw data .HID files/Mixture dataset 6`

An entry that matches nothing raises an error.

The remaining samples are split by `val_fraction`, by the dataset strategy and with its
usual options, such as `genotype_aware`. `test_fraction` is ignored. This works for every
dataset strategy, including your own.

**Related samples.** A warning is logged when a test set separates related samples, as the
model would then be tested on samples much like those it was trained on. Samples are
related when they have the same sample ID. For the R&D data, they are related when they
come from the same mixture dataset, because those mixtures share their donors: hold out
whole `Mixture dataset` folders. A dataset strategy can define its own groups by
overriding `get_leakage_group`.

**Several datasets.** With `data=concat`, the entries of both datasets are combined, and
each entry applies to both. An entry has to match in at least one of them.

**Evaluation.** Evaluating a checkpoint uses the test set it was trained with. To evaluate
on another one, give both the data and the test set, for example
`data=dnanet_rd 'data.test_set=[...]'`. When you give both `data=...` and `splitting=...`,
the checkpoint's test set is not used, so repeat `data.test_set` if it still applies.

**Cross-validation** does not support `test_set` and raises an error.

## Baseline subtraction

`baseline_method` is `classic`, `superior` or `enhanced`. It applies when
`data_loading_strategy` is `superior`:

```bash
dnanet task=train data=dnanet_rd data.dataset.baseline_method=enhanced
```

Ladders are always loaded with the `superior` baseline, because the ladder peak detection
depends on it.

## Label adjustment threshold

With `adjustment_of_annotations`, labels are moved to the actual peaks. Peaks below
`annotation_peak_threshold` RFU do not count:

```bash
dnanet task=train data=dnanet_rd data.dataset.annotation_peak_threshold=50
```

Labels without a high enough peak are removed from the scanpoint mask that the
model is trained on. The alleles themselves stay in the annotation, so allele metrics
still expect them and count them as misses.

## Analyst peak heights

The `DTH` and `DTL` reports list the height of each allele. `read_annotation_heights`
reads them, which is useful for checking metrics that are binned by height:

```bash
dnanet task=train data=dnanet_rd data.dataset.dataset_strategy.annotation_type=DTH \
  +data.dataset.dataset_strategy.read_annotation_heights=true
```

This replaces the class attribute `READ_ANNOTATION_HEIGHTS` of `NFIRnDStrategy`, which is
deprecated.

## Input scaling

The segmentation models get RFU values as input. `log_scale` applies `log(1 + x)`, and
`max_rfu` clips the input to that value and maps it to the range 0 to 1:

```bash
dnanet task=train data=dnanet_rd model.data_transform.log_scale=true model.data_transform.max_rfu=33000
```

A model has to be evaluated with the scaling it was trained with, so this is taken from
the checkpoint:

- `task=evaluate` uses the transform in the checkpoint's config. Overrides of
  `model.data_transform` on the command line take precedence.
- `task=infer` reads the scaling, `baseline_method` and `data_loading_strategy` from
  `<output_dir>/config.yaml` when the checkpoint is `<output_dir>/checkpoints/<name>.ckpt`.
  Without that file, it assumes unscaled RFU with the `superior` baseline and logs a
  warning. The options can also be given explicitly:

```bash
dnanet task=infer checkpoint=model.ckpt 'hid_profiles=[[sample.hid,ladder.hid]]' \
  log_scale=true max_rfu=33000 baseline_method=superior
```

Alleles are always called on the unscaled signal.

When you select other data for an evaluation with `data=...`, the baseline is taken from
that data config: set `data.dataset.baseline_method` if the model was trained with another.

## Ignored positions

Give positions that should not count a separate target value, and pass that value as
`ignore_index`:

```bash
dnanet task=train data=dnanet_rd model.loss.ignore_index=-1
```

These positions are left out of the loss, the segmentation metrics, the confusion matrix
and the per-RFU outcomes. The included datasets do not produce such targets, so this needs
your own dataset or transform. Evaluation takes the value from the checkpoint.

## Augmentation

`train_transform` is applied to each training item, and never to validation or test items.
It receives the item as the model would get it, normally an `(input, target)` pair, and
returns one of the same structure:

```python
import random


class RandomGain:
    """Multiply the signal with a random factor."""

    def __call__(self, item):
        x, y = item
        return x * random.uniform(0.8, 1.2), y
```

```bash
dnanet task=train data=dnanet_rd +train.data_module.train_transform._target_=my_package.RandomGain
```

It is also applied to the training part of each fold in `task=cross_validate`.
