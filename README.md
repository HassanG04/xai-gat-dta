# XAI-GAT-DTA

Two-person academic project for drug–target affinity (DTA) prediction and explainability. This repository contains a GraphDTA-GAT baseline, a proposed edge-aware GATv2 model, an ESM-2 protein embedding pipeline, training/evaluation tooling, and synthetic XAI validation.

**Important status:** both benchmark datasets are behind an unresolved authorization gate. The code has been tested with synthetic data, but no real DAVIS or KIBA model training or benchmark results are available. Do not run the benchmark commands in this README until the authorization decision has been recorded and the gate is formally updated by an authorized maintainer.

## 1. Project Overview

The project predicts a continuous affinity value from a molecular graph and a target protein sequence. DAVIS and KIBA are separate tasks with different label scales. The project preserves the benchmark's original fixed split definitions and provides a gate before benchmark access.

This is an implementation and reproducibility project, not a published performance claim. The latest local regression run reports **101 passing tests**, including synthetic model training, CPU/CUDA forward checks, molecular graph checks, Integrated Gradients, grouped SHAP, visualization, and missing-result handling. Actual pinned ESM-2 checkpoint loading and CUDA inference were separately validated with synthetic protein sequences.

## 2. Research Objectives

- Reproduce the GraphDTA-GAT model family under a documented validation-only selection protocol.
- Compare that baseline with an edge-aware GATv2 model using richer molecular features and frozen ESM-2 representations.
- Explain predictions at atom, bond, and protein-residue levels, while retaining mappings back to input SMILES and sequence positions.
- Preserve data provenance, original split identity, and test-set isolation.

The original project phase and team-submission documents remain at the repository root: [repository setup](01_REPOSITORY_SETUP.md), [data and benchmarks](02_DATA_AND_BENCHMARKS.md), [model/XAI plan](03_MODEL_XAI_AND_EXPERIMENTS.md), and [team/submission plan](04_TEAM_AND_SUBMISSION.md). See [team contributions](docs/CONTRIBUTIONS.md) for ownership and review expectations.

## 3. Implemented AI Architecture

### GraphDTA-GAT baseline

`GraphDTAGAT` is implemented in `src/xai_gat_dta/models/graphdta.py`. It uses GraphDTA's atom-only 78D molecular representation, a GAT molecular encoder with global max pooling, the source-style protein character CNN, and a regression head. It is an architecture-level reproduction of GraphDTA-GAT, not a claim of exact end-to-end reproduction: this project selects checkpoints on development validation data and does not select using test metrics.

**DeepDTA is not implemented as a model.** Its repository supplies benchmark data/provenance references; this project does not contain a DeepDTA CNN baseline.

### Proposed edge-aware GATv2

`GATv2DTA` is implemented in `src/xai_gat_dta/models/gatv2_dta.py`. It uses edge-aware GATv2 layers, residual/normalization components, graph-level pooling, projected ESM-2 residue embeddings with a mask-aware protein representation, and an MLP affinity head. This is a proposed architecture; no performance superiority is claimed.

### ESM-2 protein embeddings

The frozen protein encoder is `facebook/esm2_t12_35M_UR50D`, pinned to revision `dcbfb6f68520d5f0eacf3999b7ce707f546173f5`. It produces 480-dimensional residue vectors from hidden layer 12. BOS/EOS and padding are excluded; long sequences are processed with 1,000-residue windows and 128-residue overlap, and overlapping vectors are averaged. The cache fingerprint includes the sequence hash and embedding configuration.

### Molecular graph representations

Both graph schemas are built from RDKit molecules using canonical isomeric SMILES while retaining the original SMILES and canonical-to-input atom map:

- **GraphDTA `atom78-v1`:** 78D atom features, directed bonds, and no bond attributes; retains the upstream per-atom normalization behavior.
- **Proposed GATv2 `atom44-bond14-v1`:** 44D atom features and edge-aligned 14D bond attributes, including aromaticity, ring, and stereochemistry information.

Read the [molecular graph schema and atom mapping](docs/MOLECULAR_GRAPH_DESIGN.md) for feature categories and explainability mapping details.

## 4. Explainable AI

- **Integrated Gradients:** Captum attributions for molecular node features, directed bond features, and ESM residue embeddings, with graph connectivity fixed. The current documented baseline is zero; completeness/convergence is reported, but it does not establish biological faithfulness.
- **Grouped SHAP:** bounded permutation-based grouped attribution for atoms, chemical bonds (both directions together), and protein sequence windows. This is a controlled approximation, not unrestricted Kernel SHAP. Background choice, runtime, and stability remain considerations.
- **Visualizations:** RDKit atom/bond attribution maps, protein residue heatmaps, grouped attribution charts, training curves, and prediction plots. The explanation CLI connects these outputs to model predictions; synthetic tests validate software behavior, not real biological explanations.

## 5. Environment Requirements

The verified runtime used CPython 3.14.11, PyTorch 2.11.0, PyTorch Geometric 2.8.0, RDKit 2026.9.3, NumPy 2.5.5, SciPy 1.18.1, Transformers 4.57.1, Captum 0.9.0, SHAP 0.54.1, and Matplotlib 3.10.7. The NVIDIA validation environment used the PyTorch CUDA 12.8 build on an RTX 3070 Ti Laptop GPU with 8 GB VRAM.

The repository separates the ordinary requirements from Torch selection:

- [`requirements.txt`](requirements.txt): NumPy, RDKit, Pillow.
- [`requirements-ai.txt`](requirements-ai.txt): PyTorch, PyG, SciPy.
- [`requirements-gpu-cu128.txt`](requirements-gpu-cu128.txt): Windows/Linux CUDA 12.8 Torch wheel overlay.
- [`requirements-xai.txt`](requirements-xai.txt): Transformers, Hugging Face Hub, Safetensors, Captum, SHAP, Matplotlib.
- [`requirements-dev.txt`](requirements-dev.txt): pytest, Ruff and development pins.

The runtime and isolated package build both pin setuptools 78.1.0, which is compatible with the pinned PyTorch 2.11.0 dependency constraint.

Use Python 3.14.x. The following commands create a fresh environment; do not run them over an existing environment without first checking its installed Torch/CUDA build.

## 6. Windows CPU Installation

In PowerShell from the repository root:

```powershell
py -3.14 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

# Install the official CPU-only PyTorch 2.11 wheel first.
& $py -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu

# Install the project requirements and the package.
& $py -m pip install -r requirements.txt -r requirements-ai.txt -r requirements-dev.txt -r requirements-xai.txt
& $py -m pip install -e . --no-deps
& $py -m pip check
```

The `torch==2.11.0` requirement accepts the CPU wheel's local `+cpu` build tag. This CPU path does not install the CUDA overlay.

## 7. Windows NVIDIA CUDA 12.8 Installation

For a new NVIDIA environment, install the pinned CUDA wheel set first, then the other requirement groups:

```powershell
py -3.14 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

# This requirement file selects torch==2.11.0+cu128 from the official cu128 wheel index.
& $py -m pip install -r requirements-gpu-cu128.txt
& $py -m pip install -r requirements.txt -r requirements-dev.txt -r requirements-xai.txt
& $py -m pip install -e . --no-deps
& $py -m pip check
& $py -c "import torch, torch_geometric; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch_geometric.__version__)"
```

The verified build reported PyTorch `2.11.0+cu128`, CUDA runtime `12.8`, and PyG `2.8.0`. On an already configured machine, use `pip check` and inspect versions before installation; do not blindly replace an active working environment.

## 8. Running Automated Tests

Activate `.venv` in PowerShell, then run:

```powershell
python -m pytest -q
python -m ruff check src tests scripts
```

The latest result is **101 passed**. The suite includes small synthetic training smoke runs for both model architectures, CPU and available-CUDA forward tests, Integrated Gradients, grouped SHAP, and molecular graph/batching tests. These do not load DAVIS/KIBA samples or establish benchmark performance.

GitHub Actions uses Python 3.14 with the official PyTorch 2.11.0 CPU wheel, PyG 2.8.0, and the pinned AI/XAI requirement groups. It runs dependency checks, package import smoke tests, Ruff, and the complete test suite; it does not download ESM-2 weights or access benchmark data. The local CUDA 12.8 installation remains a separate optional environment described above.

## 9. ESM-2 Checkpoint Validation

The exact model revision was loaded with its Hugging Face tokenizer and validated on CUDA using only a synthetic 2,150-residue sequence. It returned finite `[2150, 480]` residue embeddings. The three windows were `[0,1000)`, `[872,1872)`, and `[1744,2150)`; independent overlap aggregation matched exactly (maximum absolute error `0.0`). The persistent cache was created and reused without another model forward. Peak allocated memory was 139,524,096 bytes; peak reserved memory was 178,257,920 bytes on the 8 GB RTX 3070 Ti Laptop GPU. See the [full runtime record](reports/esm_runtime_validation_final2.json) and [pinned model card/revision](https://huggingface.co/facebook/esm2_t12_35M_UR50D/tree/dcbfb6f68520d5f0eacf3999b7ce707f546173f5).

If the checkpoint is not present locally, download it explicitly, then validate it:

```powershell
python scripts/download_esm_model.py --output models/esm2_t12_35M
python scripts/validate_esm_runtime.py --sequence-length 2150 --output reports/esm_runtime_validation_new.json
```

Weights are not downloaded implicitly by imports or normal model execution.

## 10. Training and Evaluation Commands

**Do not execute these benchmark commands until both dataset authorization decisions are resolved and the existing use gate is formally updated.** Each dataset/model combination must be treated as a separate experiment.

Five-fold development validation (model selection uses development folds only):

```powershell
python scripts/run_cv.py davis --model graphdta-gat --output-root results/davis/graphdta-gat
python scripts/run_cv.py davis --model gatv2 --output-root results/davis/gatv2
python scripts/run_cv.py kiba --model graphdta-gat --output-root results/kiba/graphdta-gat
python scripts/run_cv.py kiba --model gatv2 --output-root results/kiba/gatv2
```

After the development protocol and checkpoint policy are frozen, refit and evaluate the fixed test set once:

```powershell
python scripts/refit.py davis --model gatv2 --cv-root results/davis/gatv2 --output results/davis/gatv2/final
python scripts/evaluate.py davis --model gatv2 --checkpoint results/davis/gatv2/final/final.pt --output results/davis/gatv2/test_predictions.csv
```

The test set is not used for checkpoint or hyperparameter selection. After a trained model exists and authorization includes post-hoc test explanations, generate a sample explanation with:

```powershell
python scripts/explain.py davis --sample-index 0 --checkpoint results/davis/gatv2/final/final.pt --output-dir results/davis/gatv2/explanations/0 --shap
```

To compare evaluation JSON files already present under `results/`, use `python scripts/compare_models.py --root results --output-dir reports/model_comparison`. Missing results are reported as missing, never filled with zero. At audit time, no real evaluation metrics were available.

## 11. Dataset Provenance and Authorization

The repository pins the five-file DAVIS/KIBA benchmark packages to DeepDTA commit `a546a8433a6822e958f36171c4356ad6f414d623` and GraphDTA commit `6162245c6776684b391d30610850fe7077478435`; the recorded manifests and aggregate audits report matching hashes between the two copies. No Kaggle mirror is recorded as the source.

- **DAVIS: UNRESOLVED.** The original Davis et al. study and University of Turku page provide provenance/citation instructions, but the reviewed sources do not state a license for the exact derived benchmark bundle.
- **KIBA: UNRESOLVED for this exact bundle.** The original KIBA Zenodo deposit is CC BY 4.0, but the license chain for the filtered/transformed DeepDTA bundle and split files is not established.

The authorization gate remains active. Do not load benchmark records, train, evaluate, or share benchmark-trained weights until a written rights-holder or institutional determination covers the intended use and an authorized maintainer records the evidence. Read the [dataset authorization report](reports/DATASET_PROVENANCE_AUTHORIZATION.md), [governance notes](docs/DATA_GOVERNANCE.md), and [`configs/benchmarks.json`](configs/benchmarks.json). No real DAVIS/KIBA benchmark training, evaluation, or results are available.

After authorization is documented and the gate is verified, the existing data pipeline can bootstrap, audit, preprocess, and generate EDA:

```powershell
python scripts/bootstrap_data.py --dataset all
python scripts/audit_splits.py --dataset all
python scripts/preprocess_data.py --dataset all
python scripts/run_eda.py --dataset all
```

For offline bootstrap, use the two source archives for the exact revisions in `configs/benchmarks.json` and pass their directory with `--archive-dir PATH`; the bootstrap tool verifies pinned identities and checksums. These commands are also gated and must not be used to bypass authorization.

## 12. Current Limitations

- Benchmark use remains unresolved and is blocked by the active gate; no DAVIS/KIBA benchmark experiments or model metrics are available.
- GraphDTA-GAT is not claimed as exact reproduction of the original training and test-selection procedure. DeepDTA model architecture is not implemented.
- GraphDTA protein encoding truncates at 1,000 residues; ESM-2 uses overlapping windows but its protein representation currently uses mask-aware mean pooling.
- Integrated Gradients uses a zero baseline that may be outside the chemical/protein data manifold. Completeness is not a faithfulness guarantee.
- Grouped SHAP is approximate and can be computationally expensive; explanation stability and biological faithfulness have not been established on trained benchmark models.
- No benchmark-trained-model explanations, benchmark comparison, repeated-seed confidence intervals, or biological conclusions are available.

## 13. Repository Structure

```text
configs/             Benchmark authorization and AI defaults
data/                Data dictionary and gated pipeline (records are local)
docs/                Architecture, graph schema, governance, protocol, team notes
models/              Locally downloaded ESM-2 checkpoint, when present
reports/             Audit, implementation, provenance, and validation reports
scripts/              Data audit, ESM, training, evaluation, XAI, and comparison CLIs
src/xai_gat_dta/       Data, features, models, training, explainability, visualization
tests/                Synthetic and engineering regression tests
requirements*.txt     CPU, AI, CUDA, XAI, and development dependency pins
```

Useful project documents: [AI implementation guide](docs/AI_IMPLEMENTATION.md), [implementation report](reports/AI_IMPLEMENTATION_REPORT.md), [dataset authorization audit](reports/DATASET_PROVENANCE_AUTHORIZATION.md), [data dictionary](data/README.md), [experiment protocol](docs/EXPERIMENT_PROTOCOL.md), [contribution guide](docs/CONTRIBUTIONS.md), and [project status](docs/PROJECT_STATUS.md).

## 14. References

- Davis, M. I. et al. (2011). “Comprehensive analysis of kinase inhibitor selectivity.” *Nature Biotechnology* 29, 1046–1051. [Article and supplementary data](https://www.nature.com/articles/nbt.1990); [University of Turku data page](https://staff.cs.utu.fi/~aatapa/data/DrugTarget/).
- Pahikkala, T. et al. (2015). “Toward more realistic drug-target interaction predictions.” *Briefings in Bioinformatics* 16(2), 325–337. [DOI](https://doi.org/10.1093/bib/bbu010).
- Tang, J. et al. (2014). “Making sense of large-scale kinase inhibitor bioactivity data sets: a comparative and integrative analysis.” *Journal of Chemical Information and Modeling* 54(3), 735–743. [DOI](https://doi.org/10.1021/ci400709d); [KIBA Zenodo deposit](https://zenodo.org/records/5105698).
- Öztürk, H., Özgür, A., and Ozkirimli, E. (2018). “DeepDTA: deep drug–target binding affinity prediction.” *Bioinformatics*. [DOI](https://doi.org/10.1093/bioinformatics/bty593).
- Nguyen, T. et al. (2021). “GraphDTA: predicting drug–target binding affinity with graph neural networks.” *Bioinformatics*. [DOI](https://doi.org/10.1093/bioinformatics/btaa921); [source repository](https://github.com/thinng/GraphDTA).
- Lin, Z. et al. (2023). “Evolutionary-scale prediction of atomic-level protein structure with a language model.” *Science*. [ESM-2 model card at the pinned revision](https://huggingface.co/facebook/esm2_t12_35M_UR50D/tree/dcbfb6f68520d5f0eacf3999b7ce707f546173f5).

For dataset-specific license findings and the exact pinned source commits, consult the [authorization report](reports/DATASET_PROVENANCE_AUTHORIZATION.md).
