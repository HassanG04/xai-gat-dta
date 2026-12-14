# DTA AI and Explainability Pipeline

## Current implementation

The project now has two distinct molecular contracts in `xai_gat_dta.features.molecular`:

- Both graph builders retain the exact original input in `Data.smiles`, generate `Data.canonical_smiles`, and build node rows/edge endpoints from the RDKit molecule reparsed from that canonical isomeric SMILES. `Data.atom_order` is canonical graph row order; `canonical_to_input_atom[c]` gives the original parsed-input atom index for canonical graph node `c`.
- `graphdta-atom78-v1` matches GraphDTA's upstream ligand canonicalization and uses its atom-only 78D representation. Directed bonds are in `edge_index`; no learned bond attributes are added.
- `gatv2-atom44-bond14-v1` adds edge-aligned directed 14D bond attributes. Symmetry classes indicate when individual atom attribution assignments are non-unique.

`DTADataset` and `collate_dta` in `data/dataset.py` pair records in supplied order, batch PyG graphs, and either create fixed GraphDTA sequence tokens or pad ESM residue embeddings with a boolean mask. Invalid records fail; no rows are silently removed. Duplicate drug IDs with inconsistent SMILES fail.

`GraphDTAGAT` implements the original GATNet dimensions and protein CNN from the pinned GraphDTA source: 78D nodes, 10-head 78-channel first GAT layer, 128-channel second GAT layer, global max pooling, 1000-position protein token embedding/CNN and 1024/256/1 regression head. The optimizer/loss are Adam/MSE with a default `5e-4` learning rate. The project intentionally selects on development validation loss and never selects on test metrics. Consequently this is an architecture reproduction with a leakage-safe project protocol, not an exact reproduction of the official training/evaluation script.

`GATv2DTA` uses 44D atoms, edge-aware GATv2 with 14D bond features, normalization/residual projection, mean graph pooling, 480D ESM residue embeddings with mask-aware mean pooling, and an MLP affinity head. This is a new architecture distinct from GraphDTA; no performance claim is made.

## ESM-2 behavior

`features/protein_esm.py` defaults to `facebook/esm2_t12_35M_UR50D`, pinned to revision `dcbfb6f68520d5f0eacf3999b7ce707f546173f5`, hidden layer 12, residue-level output and mean aggregation across windows. A 1000-residue chunk plus BOS/EOS stays under the configured ESM positional limit; windows advance by 872 residues (128 overlap). Overlapping residue vectors are averaged by coverage count. BOS, EOS and padding are excluded. Inference freezes the model, uses FP16 model weights on CUDA when enabled, and falls back to CPU if CUDA is unavailable. Ambiguous/unknown symbols supported by the expected ESM alphabet, including X, are passed through; unsupported symbols are rejected.

The persistent tensor cache key includes the sequence SHA-256 and all `ESMConfig` fields, including model revision, layer, pooling, local checkpoint path and window settings. The default local checkpoint is `models/esm2_t12_35M`; its sidecar records the expected model ID, revision, and SHA-256/size manifest of the checkpoint weights. The loader checks that manifest before loading. Embeddings are computed once per sequence hash and reused. Model weights are loaded with `local_files_only=True`; import, training and extraction never download them implicitly. The explicit downloader is the only repository command that requests weights. Actual checkpoint/tokenizer CUDA validation was performed on a 2,150-residue synthetic sequence; the latest measured result is in `reports/esm_runtime_validation_final2.json`.

## Split integrity and benchmark-use gate

`data/authorization.py` blocks benchmark access unless `configs/benchmarks.json` records `research_use_status: verified` and use evidence. Both DAVIS and KIBA remain `unresolved` in the checked configuration. Once authorization is resolved, `data/benchmark.py` verifies entity cardinalities, sample uniqueness, six ordered fold hashes, and the existing audit manifest before exposing records. For that integrity check, the training loader reads the test CSV to recompute its hash but never returns test records to the trainer. Training uses four development folds and the fifth as validation; `run_cv.py` rotates through all five. The fixed test records are returned only by explicit final evaluation or post-hoc explanation commands. No benchmark command should be invoked until the rights gate is resolved.

DAVIS pKd and KIBA labels remain separate source scales. The loader uses the already processed `affinity` column and does not merge datasets. The existing preprocess transformation is `9 - log10(Kd nM)` for DAVIS and identity for KIBA.

## Training and evaluation

`configs/ai_defaults.json` contains model, ESM and training defaults. `scripts/train.py` trains a single held-out development fold, uses MSE, Adam, gradient clipping, early stopping and best-checkpoint selection on validation MSE. Checkpoints carry the model configuration and selection metadata. Validation predictions, metrics, history and loss curves are saved. `scripts/run_cv.py` invokes all five fold runs and aggregates validation metrics. `scripts/evaluate.py` is the separate fixed-test command and writes prediction CSV, metrics JSON and a prediction-vs-observed plot. Metrics are MSE, RMSE, CI, Pearson and Spearman.

The default epoch/batch configuration is an engineering starting point, not an official GraphDTA result. Freeze hyperparameters/refit policy from development folds before one final test evaluation. Test metrics must never select a checkpoint, seed, model, or hyperparameter.

## Explainability and figures

`explain/ig.py` uses Captum Integrated Gradients for GATv2 node features, directed bond features and residue embeddings while holding `edge_index` fixed. The zero baseline is a mathematical reference point, not a chemically valid molecule or a natural protein sequence. The implementation checks finite values and returns Captum's convergence delta. Call it on one graph at a time. Atom scores are in canonical node order; use `canonical_to_input_atom` to map them back. Directed bond scores should be combined over the two orientations for molecule-level display. Protein scores are summed over embedding channels, with one score per original residue.

`explain/grouped.py` supplies an explicit grouped permutation-Shapley approximation and a bounded SHAP `PermutationExplainer` interface. `molecular_protein_groups` creates one feature group per atom, one group per chemical bond (both directed copies), and contiguous protein sequence windows. Select the background/reference deliberately and keep `max_evals` controlled: this approximation can still require many forwards, and stability should be checked across permutations/backgrounds. It is not unrestricted Kernel SHAP.

`visualization.py` writes atom/bond-highlighted RDKit structures, residue heatmaps, grouped attribution bars, training curves, prediction scatter plots and model comparison charts. Outputs must be generated from saved model outputs/attributions; no illustrative maps should be reported as model explanations.

## Installation and commands (PowerShell)

Run commands with the project's `.venv` Python from the repository root. On a new environment, install the CUDA build first, then base/development/XAI requirements. The CUDA requirements include the official PyTorch CUDA 12.8 wheel index; the later requirement sets do not replace Torch. For an already configured environment, inspect versions first and do not run the install commands if they already match. The same commands were checked here using `pip --dry-run` before retaining the active CUDA environment.

The tested direct package pins are:

| Component | Pin / observed version |
|---|---|
| Python | 3.14.11 |
| PyTorch | 2.11.0+cu128 |
| CUDA runtime reported by PyTorch | 12.8 |
| PyTorch Geometric | 2.8.0 |
| SciPy | 1.18.1 |
| Transformers | 4.57.1 |
| Hugging Face Hub | 0.36.0 |
| Safetensors | 0.7.0 |
| Captum | 0.9.0 |
| SHAP | 0.54.1 |
| Matplotlib | 3.10.7 |
| setuptools runtime | 78.1.0 |
| setuptools isolated PEP 517 build tool | 84.2.1 |

```powershell
# Create a clean environment with the tested Python release.
py -3.14 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip

# Install the CUDA-enabled Torch wheel first; this file uses the official cu128 index.
& .\.venv\Scripts\python.exe -m pip install -r requirements-gpu-cu128.txt

# Add project, development and AI/XAI runtime dependencies. These pins keep Torch/PyG stable.
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt -r requirements-xai.txt

# Verify the resolver and runtime after installation.
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -c "import torch, torch_geometric, scipy, transformers, captum, shap, matplotlib, setuptools; print(torch.__version__, torch.version.cuda, torch_geometric.__version__, scipy.__version__, transformers.__version__, captum.__version__, shap.__version__, matplotlib.__version__, setuptools.__version__)"
```

For an existing environment, first use the dry run and version query below. Do not reinstall Torch when the active `2.11.0+cu128`/CUDA `12.8` build is already correct:

```powershell
& .\.venv\Scripts\python.exe -m pip install --dry-run -r requirements-gpu-cu128.txt -r requirements.txt -r requirements-dev.txt -r requirements-xai.txt
& .\.venv\Scripts\python.exe -m pip check
```

`requirements-dev.txt` pins runtime setuptools 78.1.0, compatible with the tested Torch runtime. `pyproject.toml` keeps its separate isolated build-system setuptools pin; PEP 517 build isolation keeps that build tool separate from the active runtime.

Download weights only when explicitly requested:

```powershell
python scripts/download_esm_model.py --output models/esm2_t12_35M
python scripts/validate_esm_runtime.py --sequence-length 2150 --output reports/esm_runtime_validation.json
```

The validator uses only synthetic protein sequence, verifies canonical pinned local metadata and the ESM architecture, checks actual CUDA embeddings, reconstructs the overlap-weighted output from captured checkpoint hidden states, and confirms cache reuse without another forward pass. It records peak allocated/reserved GPU memory and the checkpoint weight SHA-256.

Compare existing fixed-test evaluation JSON files without filling missing runs:

```powershell
python scripts/compare_models.py --root results --output-dir reports/model_comparison
```

This writes an actual-results-only CSV and chart plus `missing_results.json`; absent or invalid metrics are listed, never set to zero.

Extract unique-sequence ESM representations (the cache is reusable across model runs):

```powershell
python scripts/extract_esm_embeddings.py davis --cache artifacts/esm_cache
```

Run five-fold development validation, separately for each model/dataset:

```powershell
python scripts/run_cv.py davis --model graphdta-gat --output-root results/davis/graphdta-gat
python scripts/run_cv.py davis --model gatv2 --output-root results/davis/gatv2
python scripts/run_cv.py kiba --model graphdta-gat --output-root results/kiba/graphdta-gat
python scripts/run_cv.py kiba --model gatv2 --output-root results/kiba/gatv2
```

After development choices are frozen, refit on all five development folds using the median of the five validation-selected best epochs:

```powershell
python scripts/refit.py davis --model gatv2 --cv-root results/davis/gatv2 --output results/davis/gatv2/final
```

After development results and the final refit policy are frozen, run one final evaluation:

```powershell
python scripts/evaluate.py davis --model gatv2 --checkpoint results/davis/gatv2/final/final.pt --output results/davis/gatv2/test_predictions.csv
```

Post-hoc explanation of a chosen fixed-test sample (never use these attributions to tune):

```powershell
python scripts/explain.py davis --sample-index 0 --checkpoint results/davis/gatv2/final/final.pt --output-dir results/davis/gatv2/explanations/0 --shap
```

## Current scientific limitations

- The local pinned ESM checkpoint was validated with synthetic sequences only. No benchmark protein sequence or affinity record was accessed.
- No benchmark training/evaluation was run: authorization status is unresolved. Existing raw/processed benchmark data were not opened by this implementation work.
- GraphDTA sequence tokenization uses the pinned source behavior and truncates to the first 1000 residues. ESM-2 instead chunks the full sequence without truncation.
- The GraphDTA CNN expects length-1000 inputs; there is no learned positional mask for GraphDTA padding.
- GATv2 uses mean pooling over residues, which discards explicit sequence order after ESM contextualization. Compare with learned attention or region pooling only as a pre-registered ablation.
- Zero IG baselines may leave the molecular/protein data manifold. Completeness is a numerical property, not a faithfulness guarantee. Run deletion/insertion or other domain-aware perturbation tests before biological interpretation.
- Symmetric atoms can be chemically indistinguishable; atom maps are valid bijections but individual symmetric-atom scores are not uniquely identifiable.
- The project has no final scientific performance evidence, confidence intervals across independent seeds, or explainability faithfulness/stability results yet.
