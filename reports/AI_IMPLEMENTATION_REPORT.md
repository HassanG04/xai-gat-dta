> Historical project record from revision 452f505. All earlier experiments are excluded from the scratch regression comparison. See [current status](../docs/PROJECT_STATUS.md).

# DTA AI and Explainability Implementation Report

**Repository:** `F:\AI\Ran_Project\xai-gat-dta`
**Branch:** `feature/mahmoud-ai`
**Scope:** Molecular graph finalization, synthetic end-to-end AI/XAI implementation, pinned ESM checkpoint validation, dependency reproducibility and result-comparison tooling. No benchmark training or benchmark-record access was performed.

## 1. Implemented components

### Phase A — Molecular graph finalization

- Preserved separate `graphdta-atom78-v1` and `gatv2-atom44-bond14-v1` contracts in `src/xai_gat_dta/features/molecular.py`.
- Both graph builders preserve the exact original text in `Data.smiles`, generate canonical isomeric `Data.canonical_smiles`, and create node rows/edge endpoints from the RDKit molecule reparsed from the canonical string. `Data.atom_order` numbers canonical graph rows; `canonical_to_input_atom[c]` maps canonical row `c` to the atom index in the original parsed input. This follows GraphDTA's upstream canonicalization step. The proposed GATv2 chirality group remains the approved 3D local-tag schema; determinism comes from canonical input ordering, not an unapproved feature-schema change.
- Retained exact GraphDTA atom category ordering, one-hot/unknown behavior, degree failure behavior, per-atom sum normalization, bidirectional connectivity, and no bond attributes. Nine synthetic SMILES are compared against a test-only reference transcription of the pinned `create_data.py` atom feature function. The upstream source canonicalizes ligand SMILES before graph creation: [pinned GraphDTA create_data.py](https://github.com/thinng/GraphDTA/blob/6162245c6776684b391d30610850fe7077478435/create_data.py).
- Extended `tests/test_molecular_graphs.py` for canonical atom mapping, chirality, E/Z and cis/trans bond categories, numerical parity, edge offsets, metadata restoration, and zero-edge graph batches.
- Kept the proposed 44D atom and 14D bond contracts, with canonical mapping and symmetry-class metadata for explainability.

### Phase B — ESM-2 pipeline

- Added `src/xai_gat_dta/features/protein_esm.py` with a frozen ESM-2 service defaulting to `facebook/esm2_t12_35M_UR50D`, pinned revision `dcbfb6f68520d5f0eacf3999b7ce707f546173f5`, layer 12, residue-level output, 1000-residue chunks and 128-residue overlap.
- BOS, EOS and padding are excluded. Chunk overlaps are averaged per original residue, yielding deterministic `[L, 480]` output without truncation. CUDA uses FP16 model weights when enabled; CPU is supported. Unsupported residue symbols fail; X is accepted and passed to the tokenizer.
- Cache identity includes sequence SHA-256 and all embedding configuration fields. Cache files store tensors plus metadata. Loads are local-only; the explicit downloader is `scripts/download_esm_model.py`.
- Downloaded and validated the exact checkpoint locally at `models/esm2_t12_35M`; the sidecar records model ID, pinned revision, and a SHA-256/size manifest for the weights. The loader verifies the manifest before reading the checkpoint. `scripts/validate_esm_runtime.py` loads the actual Hugging Face tokenizer and masked-language model locally, uses CUDA with FP16 weights, and runs only synthetic sequence data.
- Actual runtime validation used sequence length 2,150 and produced finite `float32 [2150, 480]` output. Chunks were `[0,1000)`, `[872,1872)`, `[1744,2150)`; 128-residue overlap aggregation independently reconstructed the service output with maximum absolute error 0.0. Cache creation produced one tensor file; the second call returned identical output and performed no extra forward pass.
- On the RTX 3070 Ti Laptop GPU (8,589,418,304 total bytes), model-load allocation was 70,510,592 bytes; peak allocated during inference was 139,524,096 bytes (65.84 MiB incremental; exact byte delta: 69,013,504); peak reserved was 178,257,920 bytes. First inference took 0.298 seconds in this run. Full machine/GPU variability applies.
- Checkpoint `pytorch_model.bin`: 136,052,133 bytes, SHA-256 `7fd2ba61482d90d7ea7fc7c8b7a1b7f13d3ed1fa6b709a47e34ad3c87e2458fe`. The loader reports only the two missing ESM contact-prediction head parameters, which are unused by residue embeddings; there were no unexpected checkpoint keys. All 12 encoder layers and 480-wide hidden configuration were verified. The final run used a BOM-free metadata sidecar with verified weight hash. Run record: `reports/esm_runtime_validation_final2.json`.

### Phase C — Dataset and batching

- Added `src/xai_gat_dta/data/dataset.py` with immutable `DTARecord`, schema-aware `DTADataset`, graph caching by drug ID, target sequence/embedding association validation, and `collate_dta`.
- GraphDTA proteins use the source 25-symbol vocabulary, 1-based tokens, zero padding and 1000-position truncation. GATv2 proteins are padded residue embeddings with a boolean mask. Batch records retain sample, drug and target IDs and input ordering.
- Invalid values, inconsistent SMILES per drug ID, missing target embeddings, sequence/target mismatches and malformed protein tensors raise errors. No record is silently discarded.
- Added `data/authorization.py` and `data/benchmark.py`. Benchmark access checks the unchanged use gate, verifies existing audit status and source-derived entity tables, and recomputes all six ordered pair/label SHA-256 fold hashes before exposing rows. Training receives four development folds and one held-out validation fold; fixed-test rows are not returned to training.

### Phase D — GraphDTA-GAT baseline

- Added `src/xai_gat_dta/models/graphdta.py::GraphDTAGAT`: atom-only GraphDTA input, 10-head 78-channel first GAT layer, 128-channel second layer, global max pooling, 1000-position/128D protein embedding with the original sequence CNN shape, and 1024→256→1 regression head.
- Uses MSE, Adam (default `5e-4`), configurable training, validation-only early stopping and checkpoint selection. This reproduces the major pinned GATNet dimensions and data representation but is **not claimed as an exact end-to-end reproduction**: this project intentionally rotates the five development folds and never selects checkpoints from the official test partition. Its default epochs/batch size are also project defaults, not asserted official settings.

### Phase E — Proposed GATv2

- Added `src/xai_gat_dta/models/gatv2_dta.py::GATv2DTA`: 44D atoms, 14D bond-aware `GATv2Conv`, multi-head first layer, normalization, projected residual, mean graph pooling, 480D masked mean ESM representation, and a dropout MLP regression head.
- Tensor width, edge alignment and finite outputs are checked. Chemical graph inputs remain free of explicit self-loop bonds; PyG convolution layers use their documented internal self-interaction behavior.
- This is a distinct proposed model, not a GraphDTA alias. No performance or superiority claim is made.

### Phase F — Training and evaluation

- Added `src/xai_gat_dta/training/engine.py` and `metrics.py`: reproducible seeds, Adam/MSE, sample-weighted epoch loss, gradient clipping, early stopping, validation-MSE checkpoint selection, saved history/checkpoints, prediction export, and MSE/RMSE/CI/Pearson/Spearman metrics. CI uses an `O(n log n)` rank-count implementation suitable for the benchmark sizes.
- Added `scripts/train.py`, `scripts/run_cv.py`, `scripts/refit.py`, and `scripts/evaluate.py`, driven by `configs/ai_defaults.json`.
- Five-fold CV stores fold validation predictions/metrics and summary mean/stdev. Final refit takes the median best epoch from the five validation folds and trains on all development rows. The separate fixed-test evaluation command does not feed metrics back into selection.
- Added training curves and observed-vs-predicted plots. No real benchmark run was launched.

### Phase G — Explainability

- Added `src/xai_gat_dta/explain/ig.py::integrated_gradients`: Captum IG for node features, directed bond features and residue embeddings with fixed graph connectivity. It returns feature-level values, residue sums, atom mapping metadata and Captum completeness delta. A single-graph call is supported.
- Zero tensors are the documented baseline. This is convenient and deterministic, but it may be out of the molecular/protein data manifold; completeness is not evidence of biological faithfulness.
- Added `src/xai_gat_dta/explain/grouped.py`: explicit atom, chemical-bond (both edge directions grouped together), and contiguous protein-window groups; bounded SHAP `PermutationExplainer`; and a small custom permutation-Shapley estimator. The command `scripts/explain.py --shap` runs grouped SHAP only when explicitly requested.
- Added synthetic Captum and SHAP smoke tests, including a completeness-delta threshold on a synthetic GATv2 graph. No trained-model explanation or explanation-stability/faithfulness experiment was performed.

### Phase H — Visualization

- Added `src/xai_gat_dta/visualization.py` for sign-colored RDKit atom/bond maps with a legend, residue heatmaps with colorbar, grouped-SHAP bar plots, training curves, prediction scatter plots, and comparison charts.
- `scripts/explain.py` maps canonical atom and bond scores to the original input SMILES order and writes paired molecular/protein maps plus NPZ outputs. Visual smoke tests use actual synthetic model attributions.
- Added `src/xai_gat_dta/comparison.py` and `scripts/compare_models.py`. The CLI reads expected `results/{dataset}/{model}/test_predictions.metrics.json` files, writes CSV and charts from valid existing results only, and writes a separate missing/invalid results JSON. It never substitutes zero for absent metrics. The CLI was run against the currently absent `results/` directory and correctly recorded 0 available / 4 missing expected dataset-model pairs in `reports/model_comparison/`.

### Phase I — Integration and documentation

- Added explicit commands for weight download, embedding extraction, five-fold training, all-development refit, final evaluation and post-hoc explanation.
- Added `docs/AI_IMPLEMENTATION.md` with data-flow, architecture, split policy, limitations and PowerShell commands.
- No ESM weights are fetched automatically. The use gate remains binding.

## 2. Files created or changed

### Pipeline files added

- `configs/ai_defaults.json`
- `requirements-xai.txt`
- `scripts/download_esm_model.py`
- `scripts/extract_esm_embeddings.py`
- `scripts/train.py`
- `scripts/run_cv.py`
- `scripts/refit.py`
- `scripts/evaluate.py`
- `scripts/explain.py`
- `scripts/compare_models.py`
- `scripts/validate_esm_runtime.py`
- `src/xai_gat_dta/data/authorization.py`
- `src/xai_gat_dta/data/benchmark.py`
- `src/xai_gat_dta/data/dataset.py`
- `src/xai_gat_dta/features/protein_esm.py`
- `src/xai_gat_dta/models/graphdta.py`
- `src/xai_gat_dta/models/gatv2_dta.py`
- `src/xai_gat_dta/models/__init__.py`
- `src/xai_gat_dta/training/engine.py`
- `src/xai_gat_dta/training/metrics.py`
- `src/xai_gat_dta/training/__init__.py`
- `src/xai_gat_dta/explain/ig.py`
- `src/xai_gat_dta/explain/grouped.py`
- `src/xai_gat_dta/explain/__init__.py`
- `src/xai_gat_dta/visualization.py`
- `src/xai_gat_dta/comparison.py`
- `tests/test_ai_pipeline.py`
- `tests/test_comparison.py`
- `reports/model_comparison/model_comparison.csv`
- `reports/model_comparison/model_comparison.png`
- `reports/model_comparison/missing_results.json`
- `models/esm2_t12_35M/xai_gat_dta_model_metadata.json` (weights are present locally; model artifacts are not source code)
- `reports/esm_runtime_validation_final.json`
- `reports/AI_IMPLEMENTATION_REPORT.md`

### Existing Phase 1 files updated

- `src/xai_gat_dta/features/molecular.py`
- `tests/test_molecular_graphs.py`
- `docs/MOLECULAR_GRAPH_DESIGN.md`
- `requirements-ai.txt` (SciPy declared because the metrics module uses it)
- `requirements-dev.txt` (setuptools pinned to the verified compatible 78.1.0 runtime pin)

The workspace also contained pre-existing untracked `data/data/`, `.gitignore` changes, `reports/AI_ENGINEER_AUDIT.md`, and Phase 1 files when this pipeline work began. `data/data/` and the pre-existing audit report were not opened or changed. No Git state was committed or pushed; current branch remains `feature/mahmoud-ai`.

## 3. Dependency configuration

- `requirements-ai.txt`: `torch==2.11.0`, `torch-geometric==2.8.0`, `scipy==1.18.1`.
- `requirements-gpu-cu128.txt`: official CUDA 12.8 wheel index and `torch==2.11.0+cu128` overlay.
- `requirements-xai.txt`: Transformers 4.57.1, Hugging Face Hub 0.36.0, Safetensors 0.7.0, Captum 0.9.0, SHAP 0.54.1, Matplotlib 3.10.7.
- Active verified environment: Python 3.14.11; PyTorch 2.11.0+cu128; PyTorch CUDA runtime 12.8; PyG 2.8.0; SciPy 1.18.1; NumPy 2.5.5; RDKit 2026.9.3; Pillow 13.0.0; Transformers 4.57.1; Hugging Face Hub 0.36.0; Safetensors 0.7.0; Captum 0.9.0; SHAP 0.54.1; Matplotlib 3.10.7; setuptools 78.1.0; pytest 9.1.1; Ruff 0.17.0.
- Captum 0.8 and SHAP 0.50 were initially found to impose incompatible NumPy constraints/llvmlite resolution on this Python 3.14/NumPy 2.5 environment. Captum 0.9 adds NumPy 2 support ([release notes](https://github.com/meta-pytorch/captum/releases)); SHAP 0.54.1 resolved on CPython 3.14 and installed successfully ([PyPI release](https://pypi.org/project/shap/0.54.1/)).
- `pyproject.toml` isolated build-system pin remains unchanged. Runtime/development setuptools is 78.1.0, satisfying the verified PyTorch runtime constraint.
- Safe resolver preflight: `pip install --dry-run -r requirements-gpu-cu128.txt -r requirements.txt -r requirements-dev.txt -r requirements-xai.txt` completed with all pins already satisfied; no package install/downgrade was run for this audit. `pip check` reported no broken requirements. The CUDA requirements are first, followed by base/dev/XAI requirements. The updated guide in `docs/AI_IMPLEMENTATION.md` provides exact clean-environment Windows commands and the existing-environment dry-run path.

## 4. Verification performed

- `python -m pytest -q`: **100 passed, 283 warnings**. Tests cover the molecular schemas, nine GraphDTA synthetic cases, canonical mapping/chirality, bond stereochemistry, batch offsets and metadata, CPU/CUDA forwards, one-epoch synthetic training for both models, mocked ESM behavior, Captum IG, grouped SHAP, figures, and comparison handling for present/missing/invalid metrics. Real ESM loading/inference was separately validated by the non-mocked CUDA run described above.
- `python -m ruff check .`: **passed**. Ruff emitted access-denied warnings while traversing protected/unreadable workspace entries; it reported no lint errors.
- `python -m pip check`: **passed**, no broken requirements.
- Runtime package versions: Python 3.14.11; PyTorch 2.11.0+cu128; PyG 2.8.0; SciPy 1.18.1; NumPy 2.5.5; RDKit 2026.9.3; Transformers 4.57.1; Hugging Face Hub 0.36.0; Safetensors 0.7.0; Captum 0.9.0; SHAP 0.54.1; Matplotlib 3.10.7; setuptools 78.1.0; pytest 9.1.1; Ruff 0.17.0. CUDA runtime 12.8; CUDA available; `NVIDIA GeForce RTX 3070 Ti Laptop GPU` detected. The parameterized model test exercised CUDA as well as CPU. The real ESM test used CUDA FP16 inference and measured allocated/reserved memory as above.
- CLI `--help` smoke checks passed for train, CV, refit, evaluate, explain, embedding extraction and explicit model download commands.
- `git diff --check`: passed. Branch stayed `feature/mahmoud-ai`.
- No DAVIS/KIBA benchmark rows or training/evaluation outputs were read or produced. ESM checkpoint weights are the only downloaded model files.

## 5. Actual experimental results

There are **no scientific benchmark results**. The synthetic model training, XAI and actual ESM CUDA inference demonstrate software execution, not affinity prediction quality. No RMSE/CI/Pearson/Spearman for DAVIS or KIBA is claimed. The comparison CLI was tested with temporary synthetic metric JSON fixtures; these are tests of file handling only and are not project evaluation results.

## 6. Remaining blockers and risks

1. **Research-use gate:** a scoped email approval and project-owner attestation are now recorded in `configs/benchmarks.json` and `docs/DATA_GOVERNANCE.md`. DAVIS and KIBA are authorized only for private local training, development validation, fixed-test evaluation, and aggregate results in the private repository. Both Python and PowerShell access paths recheck live GitHub private visibility. The underlying derived-bundle license status remains unresolved; no public data/weight distribution, cloud upload, or external publication is authorized.
2. **ESM checkpoint warning:** actual checkpoint/tokenizer/CUDA inference passed. Transformers initializes only the checkpoint-absent `esm.contact_head.regression.{weight,bias}` helper parameters; these are not used for embeddings. Encoder layer count and hidden dimension match the pinned model. GPU memory was measured for a 2,150-residue synthetic input, not a benchmark workload.
3. **No real model comparison:** CV/refit/evaluation commands have not run; synthetic smoke tests do not establish training convergence, performance, uncertainty, or cross-model fairness.
4. **No multiple-seed confidence interval:** CV summarizes the five prescribed folds, but repeated-seed variability is not yet orchestrated.
5. **Explainability validation:** IG completeness is checked synthetically, but zero-baseline plausibility, attribution faithfulness, SHAP stability and chemical/protein deletion tests remain future work.
6. **Model comparison evidence:** the CLI is implemented, but there are no real evaluation JSON files yet; therefore the comparison report will list all runs as missing until authorized experiments are completed.
7. **GraphDTA exact-reproduction scope:** feature construction and major GATNet dimensions follow the pinned reference; the clean validation-only selection protocol deliberately differs from the official repository behavior that evaluates/selects using test metrics. Exact full reproduction must not be claimed.

## 7. Recommended next steps

1. Resolve benchmark rights status and preserve written evidence in the project governance process; do not edit the gate to force it open.
2. Use the already downloaded pinned ESM checkpoint and runtime report as the baseline; rerun validation after any checkpoint, tokenizer or preprocessing change.
3. Once authorized, run one synthetic fold-shaped pipeline from verified processed records, then a short benchmark development-only pilot; inspect GPU memory and all split/hash checks.
4. Run five-fold CV for each model and dataset; compare matched validation folds and report fold variability.
5. Freeze a refit/checkpoint policy from development results, refit on all five development folds, then access the fixed test partition once for final metrics.
6. Evaluate explanation faithfulness and stability with controlled backgrounds and domain-aware perturbations before interpreting atom/residue scores biologically.

## 8. Final assessment

The implementation is **synthetically integrated and software-verified**, but it is **not scientifically complete**. Private benchmark use is conditionally authorized; full DAVIS/KIBA checksum/split verification remains to be run from the authenticated Windows PowerShell session. No DAVIS/KIBA model training, test evaluation, performance results, or biological explanations are claimed in this report.
