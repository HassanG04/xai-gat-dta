<p align="center">
  <img src="docs/assets/hero_banner.png" alt="XAI-GAT-DTA: Explainable Molecular Graph Attention and Protein Kinase Binding Visualization" width="100%">
</p>

<h1 align="center">XAI-GAT-DTA</h1>

<p align="center">
  <strong>Explainable Drug–Target Binding Affinity Regression with Edge-Aware Graph Attention and Full-Length Multi-Scale Protein Convolutions</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.14">
  <img src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.11">
  <img src="https://img.shields.io/badge/PyG-2.8-3C2179?style=flat-square" alt="PyTorch Geometric 2.8">
  <img src="https://img.shields.io/badge/RDKit-2026.9-0D9488?style=flat-square" alt="RDKit 2026.9">
  <img src="https://img.shields.io/badge/XAI-Captum_IG_%2B_SHAP-7C3AED?style=flat-square" alt="Captum IG and SHAP">
  <img src="https://img.shields.io/badge/Test_Split-Sealed-0F172A?style=flat-square" alt="Independent Test Sealed">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#validation">Validation</a> ·
  <a href="#explainability">Explainability</a> ·
  <a href="#data-audit">Data audit</a> ·
  <a href="#documentation-index">Documentation</a>
</p>

**XAI-GAT-DTA** predicts a continuous binding score from a drug and a protein.
The project compares three regressors trained from scratch and examines which
atoms and amino acid regions influence each prediction. No pretrained weights
or external embedding services are required.

> **Public use is limited to the synthetic demo and software checks.**
> The [benchmark permission](docs/DATA_GOVERNANCE.md) requires this repository
> to be private. Keep DAVIS and KIBA files, checkpoints, plots and study
> reports offline. The public source tree omits benchmark results.

## Quick Start

### 1. Run the notebook in Colab

Download [XAI_GAT_DTA_Regression.ipynb](notebooks/XAI_GAT_DTA_Regression.ipynb)
and upload just that file to [Google Colab](https://colab.research.google.com/).
Choose a fresh CPU runtime, leave **synthetic** mode selected and choose
**Runtime → Run all**. The notebook installs missing dependencies, trains
the three models on toy examples, evaluates a synthetic holdout and displays
attribution maps. These outputs demonstrate the software only.

### 2. Local CPU Verification &amp; Test Suite

From the repository root using **Python 3.14**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-ai.txt -r requirements-xai.txt -r requirements-dev.txt -r requirements-notebook.txt
python -m pip install -e . --no-deps

python -m pip check
python -m ruff check .
python -m pytest -q
python scripts/verify_notebook.py
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`.

## Architecture

<p align="center">
  <img src="docs/assets/architecture_overview.png" alt="XAI-GAT-DTA dual-branch GATv2-CNN architecture, explainability stack, and matched scratch baselines" width="100%">
</p>

| Regressor | Drug Input &amp; Encoder | Protein Input &amp; Encoder | Fusion &amp; Readout|
|---|---|---|---|
| **[Adapted GraphDTA-GAT](src/xai_gat_dta/models/graphdta.py)** ([Nguyen et al., 2021](https://doi.org/10.1093/bioinformatics/btaa921)) | 78-D atom graph (no bond features) → 2 GAT layers → global max pool | 25-symbol vocab, fixed 1,000-aa sequence → 1D CNN | Concatenation → MLP → scalar ŷ|
| **[AttentionDTA](src/xai_gat_dta/models/attentiondta.py)** ([Zhao et al., 2022](https://doi.org/10.1109/TCBB.2022.3170365)) | Learned SMILES embeddings (100-char cutoff) → multi-layer CNN | Learned sequence embeddings (1,200-aa cutoff) → multi-layer CNN | 8-head two-sided attention → MLP → scalar ŷ|
| **[Improved GATv2-CNN (Proposed)](src/xai_gat_dta/models/gatv2_dta.py)** | **44-D atom + 14-D directed bond graph** → 3 × 4-head edge-aware `GATv2Conv` → mean + max pool | **Full-length sequences** → learned 128-D embeddings → masked parallel CNNs (widths 3, 5, 7) → masked mean + max pool | Concatenation → MLP with final-layer dropout (0.2) &amp; train-mean bias init → scalar ŷ|

See the [layer definitions](docs/MODEL_IMPLEMENTATION.md) and
[atom and bond features](docs/MOLECULAR_GRAPH_DESIGN.md).

## Validation

The [development protocol](docs/REPEATED_DEVELOPMENT.md) rotates five folds
for each of three seeds. Four folds train the model and the remaining fold
selects the checkpoint with the lowest mean squared error. The independent
test partitions stay sealed. Fold 0 informed model design, so the protocol
also examines folds 1–4 separately.

Lower RMSE and MAE mean smaller prediction errors. The concordance index
measures how often predictions correctly rank comparable pairs. These are
regression metrics. A classification accuracy percentage would require a
different task. DAVIS and KIBA use different scales and must be evaluated
separately.

## Explainability

Integrated Gradients attributes a prediction to input features. Grouped
SHAP measures contributions from molecular groups and protein windows.
The project tests sensitivity by masking highly ranked groups and comparing
them with random masks of the same size. The [structural screen](docs/STRUCTURAL_SCREEN.md)
checks overlap with contacts inferred from experimental structures.
An attribution map alone cannot establish a binding mechanism.

## Data Audit

The [source manifests](reports/data/) identify the pinned DeepDTA and
GraphDTA files. The audit checks digests, observed pairs, ordering, fold
membership and equivalent model inputs. Preprocessing converts DAVIS
dissociation constants to pKd once and preserves observed KIBA scores.
Missing interactions remain missing. See the [data dictionary](data/README.md)
and [reconstruction requirements](DATASET_INSTRUCTIONS.md).

## Documentation Index

| Topic | Where to start |
|---|---|
| Course review | [Submission guide](SUBMISSION_README.md) · [Project status](docs/PROJECT_STATUS.md) |
| Implementation | [Models](src/xai_gat_dta/models/) · [Scripts](scripts/) · [Tests](tests/) |
| Experiment design | [Protocol differences](docs/EXPERIMENT_PROTOCOL.md) · [Execution guide](docs/TRAINING_EXECUTION_GUIDE.md) |
| Project history | [Specifications](docs/specifications/) · [Contributions](docs/CONTRIBUTIONS.md) |
| Sources and permissions | [References](docs/REFERENCES.md) · [Governance](docs/DATA_GOVERNANCE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md) |

## Authors &amp; References

**Authors** Hassan Gebril and Mahmoud Maher El-Said · *Explainable Drug–Target Interaction Research Study*

- **DAVIS:** Davis et al. (2011), *Nature Biotechnology* — [doi:10.1038/nbt.1990](https://doi.org/10.1038/nbt.1990)
- **KIBA:** Tang et al. (2014), *J. Chem. Inf. Model.* — [doi:10.1021/ci400709d](https://doi.org/10.1021/ci400709d)
- **DeepDTA:** Öztürk et al. (2018), *Bioinformatics* — [doi:10.1093/bioinformatics/bty593](https://doi.org/10.1093/bioinformatics/bty593)
- **GraphDTA:** Nguyen et al. (2021), *Bioinformatics* — [doi:10.1093/bioinformatics/btaa921](https://doi.org/10.1093/bioinformatics/btaa921)
- **AttentionDTA:** Zhao et al. (2022), *IEEE/ACM TCBB* — [doi:10.1109/TCBB.2022.3170365](https://doi.org/10.1109/TCBB.2022.3170365)
- **GATv2:** Brody et al. (2022), *ICLR* · **Integrated Gradients:** Sundararajan et al. (2017), *ICML* · **PLIP:** Salentin et al. (2015), *Nucleic Acids Research*
