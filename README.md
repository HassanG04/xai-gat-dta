<p align="center">
  <img src="docs/assets/xai-gat-dta-banner.svg" alt="Scientific illustration connecting a molecular graph and protein sequence through graph neural networks to explainable drug-target affinity prediction" width="100%">
</p>

<h1 align="center">XAI-GAT-DTA</h1>

<p align="center"><strong>Explainable drug–target affinity prediction with molecular graphs and protein language models</strong></p>

<p align="center">
  <a href="https://github.com/HassanG04/xai-gat-dta/actions/workflows/ci.yml"><img alt="CPU checks on main" src="https://github.com/HassanG04/xai-gat-dta/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="Python 3.14" src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.11.0" src="https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="PyTorch Geometric 2.8.0" src="https://img.shields.io/badge/PyG-2.8.0-3C2179">
  <img alt="RDKit 2026.9.3" src="https://img.shields.io/badge/RDKit-2026.9.3-1E8A72">
  <img alt="101 tests passing" src="https://img.shields.io/badge/tests-101%20passed-brightgreen">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#features">Features</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#validation">Validation</a> ·
  <a href="#dataset-governance">Dataset Governance</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#references">References</a>
</p>

## Overview

XAI-GAT-DTA is a two-person academic research and engineering project for predicting drug–target affinity from molecular structures and protein sequences. The implementation pairs RDKit molecular graphs with protein representations and provides atom-, bond-, and residue-level attribution methods.

The implemented systems are a **GraphDTA-GAT baseline**, a **proposed edge-aware GATv2 model**, and a frozen **ESM-2** embedding pipeline. **Integrated Gradients** and **grouped SHAP** support model-input explanations. The project also includes training, evaluation, provenance checks, and a dataset-use gate.

> **Scientific scope and data status**
>
> - **DAVIS authorization is unresolved.**
> - **KIBA authorization for the exact benchmark bundle is unresolved.**
> - Real benchmark training has not been performed, and no DAVIS/KIBA performance results are available.
> - Synthetic tests validate software behavior; they do not establish scientific or biological performance.
> - No performance superiority is claimed for the proposed GATv2 model.
> - DeepDTA is not implemented as a model in this repository.
>
> Benchmark access remains blocked by the existing authorization gate. Do not run benchmark commands until an authorized maintainer records adequate rights evidence and updates the gate.

## Architecture

```mermaid
flowchart LR
    SMILES[Drug SMILES] --> RDKit[RDKit parsing and canonical atom mapping]
    RDKit --> G78[GraphDTA atom graph · 78D]
    RDKit --> G44[Proposed atom/bond graph · 44D / 14D]
    G78 --> DGAT[GraphDTA-GAT molecular encoder]
    SEQ[Protein sequence] --> TOK[GraphDTA tokens and protein CNN]
    TOK --> DGAT
    DGAT --> DREG[GraphDTA regression head]
    SEQ --> ESM[Frozen ESM-2 · residue embeddings]
    ESM --> MASK[Mask-aware protein pooling]
    G44 --> GAT[GATv2 molecular encoder]
    GAT --> FUSE[Drug–protein fusion]
    MASK --> FUSE
    FUSE --> PREG[Affinity regression head]
    DREG --> PRED[Affinity predictions]
    PREG --> PRED
    PREG --> ATTR[GATv2 Integrated Gradients and grouped SHAP]
    ATTR --> VIZ[Molecular and protein attribution views]
```

GraphDTA-GAT follows the pinned GraphDTA-GAT implementation’s main molecular and protein encoding dimensions, with this project’s validation-only checkpoint selection. The proposed GATv2 model uses the separate 44D/14D graph contract and contextual ESM-2 residue embeddings. See the [AI implementation guide](docs/AI_IMPLEMENTATION.md) for exact tensor and protocol details.

## Features

| Deliverable | Implementation | Source / details |
|---|---|---|
| Molecular graph engineering | Canonical isomeric RDKit graphs, atom mapping, GraphDTA 78D and proposed 44D/14D schemas | [`molecular.py`](src/xai_gat_dta/features/molecular.py) · [graph design](docs/MOLECULAR_GRAPH_DESIGN.md) |
| ESM-2 embedding pipeline | Frozen `facebook/esm2_t12_35M_UR50D`, residue embeddings, overlap-aware chunking and persistent cache | [`protein_esm.py`](src/xai_gat_dta/features/protein_esm.py) |
| GraphDTA-GAT | Atom-only graph encoder, protein CNN and regression head | [`graphdta.py`](src/xai_gat_dta/models/graphdta.py) |
| Proposed GATv2 | Edge-aware attention, residual/normalization layers and masked protein pooling | [`gatv2_dta.py`](src/xai_gat_dta/models/gatv2_dta.py) |
| Training infrastructure | Reusable training, five-fold development validation, refit and fixed-test evaluation commands | [`training/`](src/xai_gat_dta/training/) · [`scripts/`](scripts/) |
| Integrated Gradients | Captum attributions for GATv2 atoms, directed bonds and protein residues | [`ig.py`](src/xai_gat_dta/explain/ig.py) |
| Grouped SHAP | Bounded permutation explanations over atom, chemical-bond and residue-window groups | [`grouped.py`](src/xai_gat_dta/explain/grouped.py) |
| Visualization | RDKit atom/bond maps, residue heatmaps, curves, and comparison figures | [`visualization.py`](src/xai_gat_dta/visualization.py) |
| Dataset governance | Provenance manifests and an authorization check before benchmark access | [`authorization.py`](src/xai_gat_dta/data/authorization.py) · [governance](docs/DATA_GOVERNANCE.md) |
| Automated testing | Synthetic molecular, model, training and XAI regression coverage | [`tests/`](tests/) · [CI workflow](.github/workflows/ci.yml) |

### Explainability notes

Integrated Gradients keeps graph connectivity fixed and currently uses a zero baseline. Grouped SHAP uses explicit interpretable feature groups and bounded permutation evaluation. These methods are engineering implementations, not evidence of biological faithfulness; baseline choice, attribution stability, and domain-aware perturbation need further study. Canonical atom attributions are mapped back to the supplied SMILES ordering before molecular visualization.

## Installation

Use Python 3.14.x. The commands below create a **new** environment. For an existing working environment, inspect the installed Torch/CUDA versions first; do not replace a working CUDA installation blindly.

### Windows CPU

```powershell
py -3.14 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt -r requirements-ai.txt -r requirements-dev.txt -r requirements-xai.txt
& $py -m pip install -e . --no-deps
& $py -m pip check
```

### Windows NVIDIA CUDA 12.8

```powershell
py -3.14 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements-gpu-cu128.txt
& $py -m pip install -r requirements.txt -r requirements-dev.txt -r requirements-xai.txt
& $py -m pip install -e . --no-deps
& $py -m pip check
& $py -c "import torch, torch_geometric; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch_geometric.__version__)"
```

The GPU requirements select PyTorch `2.11.0+cu128` from the official CUDA 12.8 wheel index. The other files pin the project’s base, AI, development, and XAI dependencies. ESM-2 weights are downloaded only by an explicit command.

### GitHub Actions CPU environment

The [`CPU checks` workflow](.github/workflows/ci.yml) uses Python 3.14 and the official CPU-only PyTorch wheel. To reproduce its dependency and verification steps in a clean Linux environment:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-ai.txt -r requirements-dev.txt -r requirements-xai.txt
python -m pip install -e . --no-deps
python -m pip check
python -m ruff check .
python -m pytest -q
```

CI does not download model weights, access benchmark data, or run benchmark training.

## Quick Start

Run the synthetic regression suite to exercise molecular graph creation, both model forward paths, synthetic training, Integrated Gradients, grouped SHAP, and visualization:

```powershell
python -m pytest -q
```

To validate the real pinned ESM-2 checkpoint locally, first download it explicitly, then run the runtime check. The validator uses synthetic protein sequence only:

```powershell
python scripts/download_esm_model.py --output models/esm2_t12_35M
python scripts/validate_esm_runtime.py --sequence-length 2150 --output artifacts/esm_runtime_validation.json
```

No DAVIS/KIBA sample or benchmark training command is part of the quick start because authorization remains unresolved.

## Validation

- **Local regression suite:** 101 tests passed, including synthetic one-epoch training for both architectures, molecular graph and batching tests, CPU and available-CUDA forwards, Integrated Gradients, grouped SHAP, visualization, and comparison handling.
- **Hosted CI:** [CPU checks passed for the feature commit](https://github.com/HassanG04/xai-gat-dta/actions/runs/49335556580). CI installs CPU PyTorch and runs dependency checks, package/import smoke tests, Ruff, and pytest.
- **Actual ESM-2 checkpoint:** the pinned tokenizer and checkpoint were loaded locally and exercised on a synthetic 2,150-residue sequence. The result was finite `[2150, 480]`; overlap reconstruction matched exactly and the persistent cache was reused. The validation record reports 139,524,096 peak allocated bytes and 178,257,920 peak reserved bytes on an RTX 3070 Ti Laptop GPU. See [`esm_runtime_validation_final2.json`](reports/esm_runtime_validation_final2.json).
- **Real benchmark experiments:** none. Synthetic validation is not a substitute for authorized, reproducible DAVIS/KIBA experiments.

## Dataset Governance

DAVIS is **unresolved** because the reviewed sources do not state a license for the exact derived benchmark bundle. KIBA’s original Zenodo deposit identifies CC BY 4.0, but authorization for the exact filtered/transformed benchmark package and fold files is **unresolved**. These are separate benchmark tasks with different label scales and must not be treated as equivalent targets.

The authorization gate remains enabled. Do not access benchmark records, train or evaluate on them, or share benchmark-derived weights until the rights determination for the exact bundle and intended use is documented and an authorized maintainer updates the gate. Read the [provenance and authorization report](reports/DATASET_PROVENANCE_AUTHORIZATION.md), [data governance notes](docs/DATA_GOVERNANCE.md), and [benchmark configuration](configs/benchmarks.json).

## Documentation

- [AI implementation guide](docs/AI_IMPLEMENTATION.md)
- [AI implementation report](reports/AI_IMPLEMENTATION_REPORT.md)
- [Dataset provenance and authorization report](reports/DATASET_PROVENANCE_AUTHORIZATION.md)
- [Molecular graph schema and atom mapping](docs/MOLECULAR_GRAPH_DESIGN.md)
- [Experiment protocol](docs/EXPERIMENT_PROTOCOL.md)
- [Data governance](docs/DATA_GOVERNANCE.md)
- [Team contributions and review status](docs/CONTRIBUTIONS.md)
- [Data dictionary](data/README.md)
- [Project setup](01_REPOSITORY_SETUP.md) · [benchmarks](02_DATA_AND_BENCHMARKS.md) · [model/XAI plan](03_MODEL_XAI_AND_EXPERIMENTS.md) · [team/submission context](04_TEAM_AND_SUBMISSION.md)

### Repository structure

```text
configs/                 Model defaults and benchmark authorization status
data/                    Data dictionary and gated acquisition/preprocessing pipeline
docs/                    Architecture, governance, experiment and team documentation
docs/assets/             Original project banner artwork
reports/                 Audits, implementation records and synthetic validation
scripts/                 Explicit embedding, training, evaluation and XAI commands
src/xai_gat_dta/         Data, molecular/protein features, models, training and XAI
tests/                   Synthetic and engineering regression tests
requirements*.txt        Pinned CPU, AI, CUDA, XAI and development dependencies
```

## References

- Davis, M. I. et al. (2011). “Comprehensive analysis of kinase inhibitor selectivity.” *Nature Biotechnology*. [Article and supplementary data](https://www.nature.com/articles/nbt.1990) · [University of Turku data page](https://staff.cs.utu.fi/~aatapa/data/DrugTarget/).
- Pahikkala, T. et al. (2015). “Toward more realistic drug-target interaction predictions.” *Briefings in Bioinformatics*. [DOI](https://doi.org/10.1093/bib/bbu010).
- Tang, J. et al. (2014). “Making sense of large-scale kinase inhibitor bioactivity data sets: a comparative and integrative analysis.” *Journal of Chemical Information and Modeling*. [DOI](https://doi.org/10.1021/ci400709d) · [KIBA Zenodo deposit](https://zenodo.org/records/5105698).
- Öztürk, H., Özgür, A., and Ozkirimli, E. (2018). “DeepDTA: deep drug–target binding affinity prediction.” *Bioinformatics*. [DOI](https://doi.org/10.1093/bioinformatics/bty593) · [source repository](https://github.com/hkmztrk/DeepDTA).
- Nguyen, T. et al. (2021). “GraphDTA: predicting drug–target binding affinity with graph neural networks.” *Bioinformatics*. [DOI](https://doi.org/10.1093/bioinformatics/btaa921) · [source repository](https://github.com/thinng/GraphDTA).
- Lin, Z. et al. (2023). “Evolutionary-scale prediction of atomic-level protein structure with a language model.” *Science*. [Pinned ESM-2 model revision](https://huggingface.co/facebook/esm2_t12_35M_UR50D/tree/dcbfb6f68520d5f0eacf3999b7ce707f546173f5).

The project began from the [four-phase setup and submission notes](01_REPOSITORY_SETUP.md), [dataset plan](02_DATA_AND_BENCHMARKS.md), [model and explainability plan](03_MODEL_XAI_AND_EXPERIMENTS.md), and [two-member workflow](04_TEAM_AND_SUBMISSION.md). Team names and review sign-offs remain as recorded in the contribution documentation; they are not inferred here.
