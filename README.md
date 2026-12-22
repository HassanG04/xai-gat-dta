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
  <img src="https://img.shields.io/badge/Study-90_Scratch_Fits-EA580C?style=flat-square" alt="90 Scratch Fits">
  <img src="https://img.shields.io/badge/Test_Split-Sealed-0F172A?style=flat-square" alt="Independent Test Sealed">
</p>

<p align="center">
  <a href="#architecture">Architecture</a> ·
  <a href="#development-benchmark-results">Benchmark Results</a> ·
  <a href="#explainability--structural-validation">Explainability &amp; Structure</a> ·
  <a href="#dataset-provenance--setting-1-audit">Data Audit</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#documentation-index">Docs</a>
</p>

---

## Overview

**XAI-GAT-DTA** is a reproducible drug–target affinity (DTA) research framework that predicts continuous binding affinity directly from **canonical SMILES molecular graphs** and **amino acid sequences**, while auditing model behavior through **Integrated Gradients (IG)**, **grouped Shapley attributions (SHAP)**, **perturbation faithfulness**, **randomized-weight controls**, and **experimental 3D contact screening (RCSB PDB / PLIP)**.

All three compared regressors train strictly **from random initialization** (no pretrained weights, no external embedding caches, no test-label leakage) on the verified **DAVIS** (pKd) and **KIBA** (KIBA score) Setting 1 development folds:

| Key Finding (90 Matched Scratch Fits · 5 Folds × 3 Seeds) | Details |
|---|---|
| **Predictive Ranking (Both Datasets)** | **AttentionDTA** achieved the lowest development validation RMSE (**0.4861** DAVIS, **0.4425** KIBA), followed by proposed **GATv2-CNN** (**0.5193** DAVIS, **0.4540** KIBA), ahead of **Adapted GraphDTA-GAT** (**0.6616** DAVIS, **0.7324** KIBA). |
| **Gain Over Adapted GraphDTA-GAT** | GATv2-CNN reduced mean validation RMSE by **21.52% on DAVIS** and **38.01% on KIBA**, and eliminated protein truncation (0% truncated vs. ~20% in GraphDTA-GAT). |
| **Perturbation Faithfulness** | Masking the top-20% SHAP-ranked input groups shifted predictions more than equal-size random masks in **78 / 90** checkpoint comparisons across ten validation examples. |
| **Structural Contact Plausibility** | Across 2 eligible DAVIS EGFR complexes (**PDB 1M17 & 1XKK**, 3 seeds), GATv2-CNN recovered **18/42** ligand contact atoms (uniform expectation: `12.10`) and **4/60** contact residues (uniform expectation: `0.47`). |
| **Strict Evaluation Boundary** | All reported metrics are **development validation** scores (`9c458d7`). Both independent fixed test splits remain **sealed**. |

> Start with the [final experimental study report](reports/FINAL_EXPERIMENTAL_REPORT.md) and the [submission & review guide](SUBMISSION_README.md).

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture_overview.png" alt="XAI-GAT-DTA dual-branch GATv2-CNN architecture, explainability stack, and matched scratch baselines" width="100%">
</p>

| Regressor | Drug Input &amp; Encoder | Protein Input &amp; Encoder | Fusion &amp; Readout | Protein Truncation |
|---|---|---|---|---|
| **[Adapted GraphDTA-GAT](src/xai_gat_dta/models/graphdta.py)** ([Nguyen et al., 2021](https://doi.org/10.1093/bioinformatics/btaa921)) | 78-D atom graph (no bond features) → 2 GAT layers → global max pool | 25-symbol vocab, fixed 1,000-aa sequence → 1D CNN | Concatenation → MLP → scalar ŷ | **20.1% DAVIS / 19.2% KIBA** |
| **[AttentionDTA](src/xai_gat_dta/models/attentiondta.py)** ([Zhao et al., 2022](https://doi.org/10.1109/TCBB.2022.3170365)) | Learned SMILES embeddings (100-char cutoff) → multi-layer CNN | Learned sequence embeddings (1,200-aa cutoff) → multi-layer CNN | 8-head two-sided attention → MLP → scalar ŷ | **12.4% DAVIS / 10.0% KIBA** |
| **[Improved GATv2-CNN (Proposed)](src/xai_gat_dta/models/gatv2_dta.py)** | **44-D atom + 14-D directed bond graph** → 3 × 4-head edge-aware `GATv2Conv` → mean + max pool | **Full-length sequences** → learned 128-D embeddings → masked parallel CNNs (widths 3, 5, 7) → masked mean + max pool | Concatenation → MLP with final-layer dropout (0.2) &amp; train-mean bias init → scalar ŷ | **0.0% (untruncated)** |

Full layer contracts, loss/optimizer settings, and attribution mappings are documented in [docs/MODEL_IMPLEMENTATION.md](docs/MODEL_IMPLEMENTATION.md) and [docs/MOLECULAR_GRAPH_DESIGN.md](docs/MOLECULAR_GRAPH_DESIGN.md).

---

## Development Benchmark Results

<p align="center">
  <img src="docs/assets/development_benchmark_results.png" alt="Matched 5-fold by 3-seed development validation RMSE, Concordance Index, R-squared, and prediction tolerance rates across DAVIS and KIBA" width="100%">
</p>

All scores below are unweighted 5-fold means per seed, summarized as **mean ± sample SD** over seeds `42`, `123`, and `2026` (90 verified fits at training revision `9c458d7`). Lower RMSE/MSE/MAE and higher CI/R² are better within each dataset's native scale.

| Dataset | Regressor | RMSE ↓ | MSE ↓ | MAE ↓ | CI ↑ | R² ↑ | Within ±0.5 | Within ±1.0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **DAVIS** *(pKd)* | **AttentionDTA** | **0.4861 ± 0.0027** | **0.2363 ± 0.0026** | **0.2591 ± 0.0039** | **0.8854 ± 0.0033** | **0.7040 ± 0.0033** | **82.15%** | **93.46%** |
| **DAVIS** *(pKd)* | **GATv2-CNN (Proposed)** | 0.5193 ± 0.0068 | 0.2698 ± 0.0070 | 0.2970 ± 0.0071 | 0.8648 ± 0.0043 | 0.6624 ± 0.0091 | 80.17% | 92.69% |
| **DAVIS** *(pKd)* | Adapted GraphDTA-GAT | 0.6616 ± 0.0159 | 0.4395 ± 0.0210 | 0.4033 ± 0.0146 | 0.8185 ± 0.0049 | 0.4499 ± 0.0276 | 74.77% | 89.32% |
| **KIBA** *(score)* | **AttentionDTA** | **0.4425 ± 0.0010** | **0.1959 ± 0.0009** | **0.2741 ± 0.0011** | **0.8507 ± 0.0007** | **0.7220 ± 0.0013** | **83.83%** | **95.43%** |
| **KIBA** *(score)* | **GATv2-CNN (Proposed)** | 0.4540 ± 0.0038 | 0.2062 ± 0.0035 | 0.2895 ± 0.0023 | 0.8412 ± 0.0020 | 0.7074 ± 0.0049 | 82.50% | 95.22% |
| **KIBA** *(score)* | Adapted GraphDTA-GAT | 0.7324 ± 0.0165 | 0.5391 ± 0.0220 | 0.4882 ± 0.0129 | 0.6896 ± 0.0090 | 0.2350 ± 0.0312 | 68.79% | 86.73% |

**Methodological transparency:**
- **Fold-0 sensitivity:** Excluding design fold 0 (which informed GATv2-CNN's readout dropout &amp; mean-bias initialization) preserves the exact ranking on both datasets (`0.4838` vs. `0.5178` vs. `0.6752` on DAVIS; `0.4423` vs. `0.4547` vs. `0.7306` on KIBA).
- **Published context:** Published GraphDTA-GAT and AttentionDTA papers used different training budgets and evaluation splits. These development scores do **not** claim superiority over either published paper; see [docs/DEVELOPMENT_RESULTS.md](docs/DEVELOPMENT_RESULTS.md) and [docs/DEVELOPMENT_DIAGNOSTICS.md](docs/DEVELOPMENT_DIAGNOSTICS.md).

---

## Explainability &amp; Structural Validation

<p align="center">
  <img src="docs/assets/xai_faithfulness_and_structure.png" alt="Explainability audit covering masking faithfulness across 90 checkpoints, seed stability cosine similarity against randomized controls, and EGFR 1M17/1XKK structural contact overlap" width="100%">
</p>

Every model exposes a continuous forward path for **128-step Integrated Gradients** (zero reference, atom/bond/residue index preserved) and **grouped permutation SHAP** (RDKit BRICS chemical fragments, bond features, and 32-residue sequence windows).

- **Perturbation Faithfulness (`78 / 90` Top &gt; Random):** Zeroing the top-20% SHAP-ranked groups produced substantially larger median prediction shifts than equal-size random or bottom-20% masks across all six dataset–model cells.
- **Seed Stability &amp; Honest Limits:** Grouped SHAP agreement across training seeds was moderate-to-high on DAVIS (`0.59` GATv2-CNN, `0.82` GraphDTA-GAT) and on KIBA baselines (`0.95` GraphDTA-GAT, `0.90` AttentionDTA), while **GATv2-CNN showed weak KIBA seed agreement (`0.08`)** below its randomized control (`0.13`)—an important stability caveat reported transparently in [docs/EXPLANATION_RESULTS.md](docs/EXPLANATION_RESULTS.md).
- **Experimental Structural Screen (PDB [1M17](https://www.rcsb.org/structure/1M17) &amp; [1XKK](https://www.rcsb.org/structure/1XKK), [UniProt P00533](https://www.uniprot.org/uniprotkb/P00533/entry)):** Two DAVIS EGFR complexes met the strict exact-identity structural criteria (no exact KIBA complex qualified). Across 6 runs per model (2 structures × 3 seeds), GATv2-CNN matched **18/42** top-fifth contact atoms (vs. `12.10` uniform expectation) and **4/60** top-10 contact residues (vs. `0.47` uniform expectation; 2/6 runs with a residue hit). Per-case molecular attribution maps stay on the authorized local machine; see [docs/STRUCTURAL_SCREEN.md](docs/STRUCTURAL_SCREEN.md).

---

## Dataset Provenance &amp; Setting 1 Audit

<p align="center">
  <img src="docs/assets/dataset_audit_eda.png" alt="DAVIS and KIBA Setting 1 matrix coverage, development affinity quartiles, protein length truncation cutoffs, and input-key overlap audit" width="100%">
</p>

Both benchmarks are verified byte-for-byte against pinned revisions of [DeepDTA](https://github.com/hkmztrk/DeepDTA/tree/a546a8433a6822e958f36171c4356ad6f414d623) and [GraphDTA](https://github.com/thinng/GraphDTA/tree/6162245c6776684b391d30610850fe7077478435) using SHA-256 digests, Git blob IDs, safe non-pickle binary matrix parsing, and ordered fold pair-label hashes.

| Setting 1 Audit | Matrix Shape | Observed Pairs | Development (5 Folds) | Sealed Test | Shared Dev–Test Keys | Conflicting Dev Keys | Invalid SMILES |
|---|---|---:|---:|---:|---:|---:|---:|
| **[DAVIS](reports/data/davis_processed_verification.json)** | `68 × 442` | 30,056 *(0% NaN)* | 25,046 | 5,010 | 577 | 450 | 0 |
| **[KIBA](reports/data/kiba_processed_verification.json)** | `2,111 × 229` | 118,254 *(75.5% NaN)* | 98,545 | 19,709 | 139 | 213 | 0 |

> **Governance &amp; Split Caveat:** Original sample ordinals and ID pairs are strictly disjoint, but distinct IDs can map to identical structures or sequences across partitions (63 excess sequence IDs in DAVIS; 43 excess SMILES IDs in KIBA), and AttentionDTA's sequence cutoffs introduce 133 additional KIBA input collisions. Raw/processed benchmark records, checkpoints, and per-case plots remain local and Git-ignored under [docs/DATA_GOVERNANCE.md](docs/DATA_GOVERNANCE.md).

---

## Quick Start

### 1. Interactive Synthetic Demo (Google Colab — No Private Data Needed)

Download [notebooks/XAI_GAT_DTA_Regression.ipynb](notebooks/XAI_GAT_DTA_Regression.ipynb), open it in Google Colab on a fresh CPU runtime, keep the default **synthetic** mode selected, and click **Run all**. The self-contained notebook installs dependencies, runs 5-fold cross-validation, refits all three models, evaluates a synthetic holdout, and renders nine attribution plots. *(Synthetic outputs verify end-to-end software execution only and have no biological meaning.)*

### 2. Local CPU Verification &amp; Test Suite

From the repository root using **Python 3.14**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-ai.txt -r requirements-xai.txt -r requirements-dev.txt -r requirements-notebook.txt
python -m pip install -e . --no-deps --no-build-isolation

python -m pip check
python -m ruff check .
python -m pytest -q
python scripts/verify_notebook.py
```

*(On Linux/macOS activate with `source .venv/bin/activate`. For CUDA 12.8 GPU setups, benchmark acquisition, checkpoint verification, and power-loss recovery, follow [docs/TRAINING_EXECUTION_GUIDE.md](docs/TRAINING_EXECUTION_GUIDE.md) and [DATASET_INSTRUCTIONS.md](DATASET_INSTRUCTIONS.md).)*

---

## Repository Structure

```text
xai-gat-dta/
├── configs/                  # Pinned benchmark manifests & experiment configurations
├── data/                     # Data dictionary (raw/ and processed/ stay local & Git-ignored)
├── docs/
│   ├── assets/               # Verified README figures & editorial banner
│   ├── MODEL_IMPLEMENTATION.md
│   ├── DEVELOPMENT_RESULTS.md
│   ├── EXPLANATION_RESULTS.md
│   ├── DATA_GOVERNANCE.md
│   └── ...                   # Protocols, diagnostics, structural screen, execution guide
├── notebooks/
│   └── XAI_GAT_DTA_Regression.ipynb
├── reports/
│   ├── FINAL_EXPERIMENTAL_REPORT.md
│   ├── DATASET_PROVENANCE_AUTHORIZATION.md
│   └── data/                 # Aggregate SHA-256 manifests, split audits, and dev-only EDA JSONs
├── scripts/                  # CLI entry points for data audit, 90-fit CV, refit, XAI & reporting
├── src/xai_gat_dta/
│   ├── data/                 # Authorization guard, safe matrix parser, Setting 1 splits & EDA
│   ├── features/             # RDKit 78-D GraphDTA & 44-D/14-D GATv2 molecular graph builders
│   ├── models/               # GraphDTA-GAT, AttentionDTA, GATv2-CNN & ablation controls
│   ├── training/             # Seeded engine, recovery checkpoints, metrics (MSE/RMSE/CI/R²)
│   └── explain/              # Captum Integrated Gradients, grouped BRICS/window SHAP & masking
└── tests/                    # Synthetic CPU & GPU-recovery unit/integration test suite
```

---

## Documentation Index

| Area | Document | Summary |
|---|---|---|
| **Executive Report** | [reports/FINAL_EXPERIMENTAL_REPORT.md](reports/FINAL_EXPERIMENTAL_REPORT.md) | Concise synthesis of the 90-fit study, XAI audit, and scope limits |
| **Submission Guide** | [SUBMISSION_README.md](SUBMISSION_README.md) | Offline review workflow, verification commands, and delivery boundaries |
| **Model &amp; XAI Spec** | [docs/MODEL_IMPLEMENTATION.md](docs/MODEL_IMPLEMENTATION.md) | Architecture contracts, Captum IG / grouped SHAP specs, structural schema |
| **Molecular Graphs** | [docs/MOLECULAR_GRAPH_DESIGN.md](docs/MOLECULAR_GRAPH_DESIGN.md) | Canonical RDKit atom/bond featurization and index mapping |
| **Benchmark Results** | [docs/DEVELOPMENT_RESULTS.md](docs/DEVELOPMENT_RESULTS.md) | Complete 5-fold × 3-seed tables, fold-0 sensitivity, tolerance rates &amp; context |
| **Repeated Study** | [docs/REPEATED_DEVELOPMENT.md](docs/REPEATED_DEVELOPMENT.md) | 90-fit experimental grid, design pilot, and checkpoint verification |
| **XAI &amp; Biology** | [docs/EXPLANATION_RESULTS.md](docs/EXPLANATION_RESULTS.md) · [docs/STRUCTURAL_SCREEN.md](docs/STRUCTURAL_SCREEN.md) | Masking faithfulness, seed stability, randomized controls &amp; EGFR 1M17/1XKK |
| **Diagnostics** | [docs/DEVELOPMENT_DIAGNOSTICS.md](docs/DEVELOPMENT_DIAGNOSTICS.md) | Bias/dropout investigation and systematic error analysis |
| **Execution &amp; Data** | [docs/TRAINING_EXECUTION_GUIDE.md](docs/TRAINING_EXECUTION_GUIDE.md) · [DATASET_INSTRUCTIONS.md](DATASET_INSTRUCTIONS.md) | Local CPU/GPU setup, recovery runner, and authorized benchmark pipeline |
| **Governance** | [docs/DATA_GOVERNANCE.md](docs/DATA_GOVERNANCE.md) · [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) | Source provenance, private-repository gate, and evaluation rules |
| **Status &amp; Credits** | [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) · [docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md) · [docs/REFERENCES.md](docs/REFERENCES.md) | Milestone log, team roles, and primary literature citations |

---

## Authors &amp; References

**Authors:** Hassan Gebril and Mahmoud Maher El-Said · *Explainable Drug–Target Interaction Research Study*

- **DAVIS:** Davis et al. (2011), *Nature Biotechnology* — [doi:10.1038/nbt.1990](https://doi.org/10.1038/nbt.1990)
- **KIBA:** Tang et al. (2014), *J. Chem. Inf. Model.* — [doi:10.1021/ci400709d](https://doi.org/10.1021/ci400709d)
- **DeepDTA:** Öztürk et al. (2018), *Bioinformatics* — [doi:10.1093/bioinformatics/bty593](https://doi.org/10.1093/bioinformatics/bty593)
- **GraphDTA:** Nguyen et al. (2021), *Bioinformatics* — [doi:10.1093/bioinformatics/btaa921](https://doi.org/10.1093/bioinformatics/btaa921)
- **AttentionDTA:** Zhao et al. (2022), *IEEE/ACM TCBB* — [doi:10.1109/TCBB.2022.3170365](https://doi.org/10.1109/TCBB.2022.3170365)
- **GATv2:** Brody et al. (2022), *ICLR* · **Integrated Gradients:** Sundararajan et al. (2017), *ICML* · **PLIP:** Salentin et al. (2015), *Nucleic Acids Research*
