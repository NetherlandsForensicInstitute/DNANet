# DNANet
![Python Version from PEP 621 TOML](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FNetherlandsForensicInstitute%2FDNANet%2Frefs%2Fheads%2Fmain%2Fpyproject.toml&logo=python&label=Python&color=bright-green)
![GitHub License](https://img.shields.io/github/license/NetherlandsForensicInstitute/DNANet)
![GitHub Issues or Pull Requests](https://img.shields.io/github/issues/NetherlandsForensicInstitute/DNANet)
[![pdm-managed](https://img.shields.io/endpoint?url=https%3A%2F%2Fcdn.jsdelivr.net%2Fgh%2Fpdm-project%2F.github%2Fbadge.json)](https://pdm-project.org)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)


Deep learning framework for forensic DNA electropherogram (EPG) analysis.
Developed at the Netherlands Forensic Institute (NFI).

This a Python repository that can be used to analyze DNA profiles using deep learning. It contains functionality to parse .hid files and train and
evaluate models. The pre-trained U-Net provided can be used to call alleles in a DNA profile.

## Components

DNANet consists of three components:

| Component | Location / entry point | What it does |
|-----------|------------------------|--------------|
| **Machine learning** | `dnanet task=train\|evaluate\|cross_validate\|infer` | Train, evaluate and cross-validate deep learning models (U-Net, PeakNet, autoencoders) on `.hid` data, and call alleles in new profiles with a trained checkpoint |
| **Synthetic data** | [`src/synthetic-profile-generation/`](src/synthetic-profile-generation/README.md) | Two-step pipeline: simulate DNA mixtures in R (`simDNAmixtures`), then turn them into realistic synthetic EPGs with a GAN-based generator (TensorFlow) |
| **Label tool** | `dnanet-label` | Interactive matplotlib UI to annotate peaks (Allele, Stutter, PullUp, ...) and compare annotators, stored as CSV |

Machine learning is the main Python package. The synthetic data pipeline is a
standalone folder with its own R and TensorFlow environments. The DNAnnotator
ships with the package. See the [synthetic data](docs/tools/synthetic-data.md)
and [DNAnnotator](docs/tools/DNAnnotator.md) documentation.

If you find this repository useful, please cite
```bibtex
@ARTICLE{Benschop2019,
      title     = "An assessment of the performance of the probabilistic genotyping
                   software {EuroForMix}: Trends in likelihood ratios and analysis
                   of Type {I} \& {II} errors",
      author    = "Benschop, Corina C G and Nijveld, Alwart and Duijs, Francisca E
                   and Sijen, Titia",
      journal   = "Forensic Sci. Int. Genet.",
      volume    =  42,
      pages     = "31--38",
      year      =  2019,
    }
```
for the R&D data, and
```bibtex
@ARTICLE{de-Wit2025,
    title = {Making AI accessible for forensic DNA profile analysis},
    journal = {Forensic Science International: Genetics},
    volume = {81},
    pages = {103345},
    year = {2026},
    issn = {1872-4973},
    doi = {https://doi.org/10.1016/j.fsigen.2025.103345},
    url = {https://www.sciencedirect.com/science/article/pii/S1872497325001255},
    author = {
        Abel K.J.G. de Wit and Claire D. Wagenaar and Nathalie A.C. Janssen and Brechtje Hoegen
        and Judith van de Wetering and Huub Hoofs and Simone Ariëns and Corina C.G. Benschop
        and Rolf J.F. Ypma
        }
}
```
for the code and model.

For work related to the Data synthetization please cite the following:
```bibtex
@ARTICLE{Taylor2025,
    title = {Simulating realistic short tandem repeat capillary electrophoretic signal using a generative adversarial network},
    journal = {Expert Systems with Applications},
    volume = {280},
    pages = {127536},
    year = {2025},
    doi = {https://doi.org/10.1016/j.eswa.2025.127536},
    author = {D. A. Taylor and M. Humphries}
}
```

When using the DNAnnotator for annotating DNA profiles, please cite:
```bibtex
@MISC{Sexton,
    title = {DNAnnotator: A Labelling Tool for the Generation of Annotated DNA Profile Datasets},
    author = {K. Sexton and C. Cammareri and D. van Dijk and F. E. Duijs and L. Robles de Medina and B. Hoegen and C. C. G. Benschop and R. J. F. Ypma},
    howpublished = {SSRN},
    year = {2026},
    doi = {https://dx.doi.org/10.2139/ssrn.7537007},
    url = {https://ssrn.com/abstract=7537007}
}
```


## Capabilities

End-to-end pipelines for STR profile analysis from capillary electrophoresis `.hid` files:

- **Segmentation** — Binary pixel-level labeling of EPG signals (U-Net + Dice loss)
- **Classification** — Multi-class peak classification (allele vs stutter vs noise)
- **Reconstruction** — Autoencoder-based EPG profile reconstruction
- **Combined PeakNet** — Per-position classification with integrated classification head

## Architecture

```
src/dnanet/
├── cli.py                  # Hydra entry point (train / evaluate / cross_validate / infer)
├── core/                   # Domain primitives (allele, marker, panel, constants, annotation)
├── data/                   # Data loading & preprocessing
│   ├── datamodule.py       # Lightning DataModule
│   ├── splitting.py        # Train/val/test splits, cross-validation
│   ├── preprocessing/      # Peak extraction, baseline correction, scaling
│   ├── strategies/         # Dataset strategies, scaling strategies (PPF6C, GlobalFiler, Y23)
│   ├── cache/              # Cached data pipeline
│   ├── ladders/            # Allele ladder catalogs
│   └── parsing/            # .hid file parser
├── models/                 # Neural network architectures (nn.Module)
│   ├── unet.py             # U-Net segmentation
│   ├── autoencoder.py      # 1D autoencoders (standard, per-dye, shared-weight, Fourier)
│   ├── peak_classifier.py  # Peak classification network
│   ├── peaknet.py          # Combined classifier, peak-only classifier
│   └── loss.py             # DiceLoss, FocalLoss
├── modules/                # Lightning modules (training logic + metrics)
│   ├── base.py             # BaseTaskModule
│   ├── segmentation.py     # SegmentationModule
│   ├── classification.py   # ClassificationModule
│   ├── reconstruction.py   # ReconstructionModule
│   └── peaknet.py          # PeakNetModule
├── tasks/                  # Task runners (dispatched by CLI)
│   ├── train.py
│   ├── evaluate.py
│   ├── cross_validate.py
│   └── infer.py
├── infer/                  # Batch inference pipeline for allele calling
│   ├── pipeline.py         # Checkpoint-based prediction pipeline
│   └── output.py           # Inference output formatting
├── evaluation/             # Metrics & visualization
│   ├── metrics/            # Allele-level, per-RFU metrics
│   ├── allele_caller.py    # Allele calling strategies
│   ├── callbacks/          # Lightning callbacks for evaluation
│   └── visualization.py    # EPG plotting
├── tools/                  # CLI tools
│   └── dnannotator/          # Interactive annotation tool (dnanet-label)
└── logging.py              # Loguru configuration
```

### Design patterns

- **Command** — CLI dispatches to task functions, each receives full Hydra config
- **Composition over Inheritance** — Hydra composes YAML config groups (data, model, train, logging) at runtime
- **Strategy** — Kit-agnostic scaling via strategy pattern (PowerPlex Fusion 6C, GlobalFiler, PowerPlex Y23)

## Tech stack

- **Deep learning**: PyTorch 2.5+, Lightning 2.4+, torchmetrics
- **Configuration**: Hydra + OmegaConf (YAML config groups, CLI overrides)
- **Data**: NumPy, SciPy, construct
- **Tracking**: MLflow (experiment tracking)
- **Logging**: Loguru
- **Quality**: Ruff, mypy, pytest + coverage
- **Build**: hatchling

## Install

```bash
pip install -e ".[tools]"
```

Requires Python 3.12 or 3.13 (`>=3.12,<3.14`).

## Pre-commit hooks

Install pre-commit to validate code before each commit and push:

```bash
pdm run pip install pre-commit
pre-commit install
pre-commit install --hook-type pre-push
```

This runs **ruff lint + format** on every commit and **pytest** before each push.

To run all hooks manually:

```bash
pre-commit run --all-files
```

## Usage

```bash
# Train U-Net segmentation on NFI R&D dataset
dnanet task=train data=dnanet_rd model=unet

# Train on ProvedIT dataset
dnanet task=train data=provedit model=unet

# Evaluate a checkpoint
dnanet task=evaluate data=dnanet_rd model=unet checkpoint=outputs/.../best.ckpt

# K-fold cross-validation (6 folds by default, see splitting.k_folds)
dnanet task=cross_validate data=dnanet_rd model=unet

# Override any config from CLI
dnanet task=train data=dnanet_rd model=unet train.learning_rate=0.0001 train.batch_size=32

# Call alleles in new profiles with a trained model
dnanet task=infer checkpoint=outputs/.../best.ckpt kit=PPF6C hid_profiles='["sample.HID"]'

# Interactive annotation tool (see "Label tool" below)
dnanet-label tools.user=Alice tools.filepath=annotations.csv
```

### Label tool

`dnanet-label` opens one profile at a time in an interactive window, pre-marks
detected peaks, and lets you assign a category to each span. Annotations are
appended to a CSV file when you close the window.

```bash
# Annotate (creates annotations.csv if missing)
dnanet-label tools.user=Alice tools.filepath=annotations.csv

# Annotate another dataset
dnanet-label data=provedit tools.user=Alice tools.filepath=annotations.csv

# Compare annotators: folder of CSVs, read-only
dnanet-label tools.filepath=annotations/ tools.compare=true
```

Arguments are Hydra overrides (`data=`, `tools.*`), not `--flags`. Key controls:
**Ctrl+drag** draws a span, **0-9/f/o** sets the category of the hovered span,
**Delete** removes it, **q** saves and quits. Requires Tk (`tkinter`) for the
interactive window. Full reference: [docs/tools/DNAnnotator.md](docs/tools/DNAnnotator.md).

## Configuration

All parameters composed from `conf/` YAML groups:

| Group | Path | Purpose |
|-------|------|---------|
| data | `conf/data/*.yaml` | Dataset selection & loading |
| model | `conf/model/*.yaml` | Architecture hyperparameters |
| training | `conf/train/*.yaml` | Optimizer, LR, epochs, early stopping |
| evaluation | `conf/evaluate/*.yaml` | Eval metrics & allele calling |
| splitting | `conf/splitting/*.yaml` | Train/val/test ratios, CV folds |
| logging | `conf/logging/*.yaml` | CSV logger, TensorBoard, MLflow |
| metrics | `conf/metrics/*.yaml` | Binary, multi-class, MSE metrics |

Master config: `conf/config.yaml` — Hydra merges selected groups at runtime.

## Datasets

| Config key | Description |
|------------|-------------|
| `dnanet_rd` | NFI R&D 2p-5p mixture dataset, auto-downloaded from [Hugging Face](https://huggingface.co/datasets/NetherlandsForensicInstitute/DNANet_2p5pMixture_PPF6C_2024) with the `hub` extra |
| `provedit` | ProvedIT benchmark dataset |
| `peaks_rd` | Pre-extracted peaks |

## Evaluation

Metrics computed per task:

- **Segmentation**: Dice score, pixel accuracy, precision, recall
- **Classification**: Per-class precision, recall, F1; allele-level metrics
- **Reconstruction**: MSE, per-RFU error analysis
- **Allele calling**: Genotype Concordance Rate (GCR), stutter detection

## Tests & quality

```bash
# Run tests with coverage
pdm run pytest

# Lint
pdm run ruff check

# Type check
pdm run mypy
```

## License

Apache-2.0
