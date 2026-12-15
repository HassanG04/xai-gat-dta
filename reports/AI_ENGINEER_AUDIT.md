> Historical project record from revision 452f505. All earlier experiments are excluded from the scratch regression comparison. See [current status](../docs/PROJECT_STATUS.md).

# Comprehensive AI and Explainability Engineering Audit

**Audit date:** 2026-12-11
**Checkout:** `main`, HEAD `bd4179986a8f91266d72cf41474da2cb43dc9481`
**Compared ref:** `origin/feat/data-pipeline`, `25918d722fa4c08e078432457f87c239a1d1fdd0`
**Scope:** read-only audit of the repository and local data tree. No source, configuration, data, notebook, or Git state was changed. This report is the only new file.

## A. Executive Summary

This checkout is a credible, unusually well-documented **dataset ingestion, provenance, split-audit, and exploratory-data-analysis scaffold**, but it is **not yet an AI/model or explainability implementation**. `src/xai_gat_dta/` contains only data modules; the inventory has no molecular graph featurizer, graph dataset/batching layer, ESM-2 integration, model, trainer, evaluator, attribution code, or visualization pipeline. That finding agrees with the handoff in `docs/AI_ENGINEER_HANDOFF.md`, but is independently supported by the actual module inventory.

The positive foundation is concrete: `configs/benchmarks.json` pins DeepDTA and GraphDTA source commits and contains per-file SHA-256, byte-size, and Git blob references; raw snapshots for both sources and processed DAVIS/KIBA tables exist under the local, untracked `data/data/`; preprocessing decodes the legacy matrix without calling `pickle.load`, preserves dictionary order and missing values, applies DAVIS `9 - log10(Kd_nM)`, leaves KIBA values unchanged, and validates six disjoint exhaustive folds. Reports under `reports/data/` contain manifests, split audit results, and aggregate EDA. The repository records 40 passing CPU tests and successful lint/dependency checks in `docs/AI_ENGINEER_HANDOFF.md`; those checks were not rerun during this read-only audit.

Three blockers dominate. First, both processed benchmark bundles have `research_use_status: unresolved`; the CLI explicitly gates acquisition, preprocessing, audit, and EDA unless marked verified (`src/xai_gat_dta/data/cli.py:15-17`). The original KIBA Zenodo deposit has CC BY 4.0, but the derived DeepDTA/GraphDTA bundles remain separately unresolved. The DAVIS source license is unstated and its derived bundle is unresolved (`configs/benchmarks.json`). Second, all model and XAI work remains unbuilt. Third, no benchmark training or final experiment exists, so the project is not ready for model training or explainability experiments.

The local data, manifests, EDA, governance notes, and tests are reusable after legal/use review. Do not treat the documentation’s prior successful verification as a rerun in this audit. `python` was unavailable in the current shell, so I could not independently recompute the on-disk SHA checks or row-level CSV invariants. The reports claim those were checked in the earlier pipeline run; this limitation is explicit below.

## B. Repository Inventory

### Tracked implementation

- `src/xai_gat_dta/data/`: `download.py`, `preprocess.py`, `splits.py`, `eda.py`, `cli.py`, and package initializers. There are no `models/`, `features/`, `training/`, `evaluation/`, `xai/`, or visualization modules.
- `scripts/`: `bootstrap_data.py`, `preprocess_data.py`, `audit_splits.py`, and `run_eda.py`. No model training, evaluation, attribution, or figure-generation entry points are present.
- `configs/benchmarks.json`: source revisions, expected benchmark shapes/counts, file manifests, transformation expectations, and dataset-use status. No model/ESM/training configuration exists.
- `tests/`: `test_data.py` and `test_environment.py`. These cover the data/environment scaffold; no graph/model/ESM/attribution tests exist.
- `reports/data/`: DAVIS/KIBA audit JSON, EDA JSON, and DeepDTA/GraphDTA source manifest JSON.
- `docs/`: `AI_ENGINEER_HANDOFF.md`, `DATA_GOVERNANCE.md`, `EXPERIMENT_PROTOCOL.md`, `PROJECT_STATUS.md`, `REFERENCES.md`, and contributions information. Root planning files include `01_REPOSITORY_SETUP.md` through `04_TEAM_AND_SUBMISSION.md`.
- Dependencies are declared in `pyproject.toml`, `requirements.txt`, and `requirements-dev.txt`. The handoff documents that model-stack dependencies are deferred; no ESM, PyTorch Geometric, Captum, or SHAP implementation dependency is evidenced in the present runtime requirements.
- No notebooks were found in the repository file inventory. There are no model checkpoints, prediction outputs, or trained-run records in the tracked inventory.

### Local data tree

`data/data/` is untracked in `git status` and was left untouched. It contains:

- `raw/DeepDTA/a546a8433a6822e958f36171c4356ad6f414d623/{davis,kiba}/`: `Y`, `ligands_can.txt`, `proteins.txt`, and `folds/{train_fold_setting1.txt,test_fold_setting1.txt}`.
- `raw/GraphDTA/6162245c6776684b391d30610850fe7077478435/{davis,kiba}/`: the same five benchmark files.
- `processed/v1/{davis,kiba}/`: `affinity_raw.npy`, `drugs.csv`, `targets.csv`, `development.csv`, and `test.csv`.

This presence is verified from the directory listing, not from a fresh digest calculation. The data and status reports say it is intentionally excluded from Git. Keep it local until use/redistribution terms are resolved.

### Git reference comparison

`origin/feat/data-pipeline` exists and was inspected with `git show`, `git diff`, and `git ls-tree`; no checkout or mutation was done. It differs from `main` in `configs/benchmarks.json` and governance/status documentation (including deletion of `docs/AI_ENGINEER_HANDOFF.md` relative to this main tree). It introduces no graph/model/ESM/XAI files. The working tree initially had the pre-existing `?? data/data/` entry; this audit added only this report.

## C. Dataset Provenance and Quality

### Sources and provenance evidence

`configs/benchmarks.json` pins DeepDTA `hkmztrk/DeepDTA` commit `a546a8433a6822e958f36171c4356ad6f414d623` (tree `5925ed405be2a680971045d86fb7e5bb41d79b2b`) and GraphDTA `thinng/GraphDTA` commit `6162245c6776684b391d30610850fe7077478435` (tree `19f9a520f8250bebf6b6c06c4bf4e5766ad65235`). Each dataset config records five expected raw-file sizes, SHA-256 digests, and source-specific Git blob IDs. `src/xai_gat_dta/data/download.py:27-36` checks byte length, Git blob SHA-1, and SHA-256; `:44-109` stages only pinned paths and writes source manifests. Local raw directories use those revision names. The aggregate audit JSON says the two source copies match and includes split/pair-label hashes. This is a strong provenance design, but this audit did not rerun byte verification because Python was unavailable.

The pinned DeepDTA data README says `Y` contains Kd in nM for DAVIS and KIBA scores for KIBA, NaNs mean there is no experimental measurement, and the train file contains five development folds with a common fixed test fold. It defines fold indices through the row-major order of observed non-NaN cells. The University of Turku DAVIS data page supplies the original assay data/citation route. Zenodo record 5105698 describes KIBA as an integrated bioactivity score and explicitly lists CC BY 4.0. Those sources support the provenance interpretation; they do not by themselves resolve terms for a separately processed benchmark bundle.

### Expected and recorded benchmark statistics

| Dataset | Expected IDs/matrix | Expected observed pairs | Recorded processed data / audit |
|---|---:|---:|---|
| DAVIS | 68 drugs × 442 targets | 30,056 | Audit docs report 30,056 observed, 0 missing, dev folds 5,010 / 5,009 / 5,009 / 5,009 / 5,009 and test 5,010. |
| KIBA | 2,111 drugs × 229 targets | 118,254 | Audit docs report 118,254 observed, 365,165 missing matrix cells, five development folds of 19,709 and test 19,709. |

These exact counts appear in `configs/benchmarks.json`, `reports/data/{davis,kiba}_audit.json`, and `docs/PROJECT_STATUS.md`. The checked-in/local processed file names and earlier EDA establish that a processed snapshot is present. I could not re-read CSV rows or compare them with `affinity_raw.npy` in this session, so CSV-to-matrix consistency is **recorded as previously audited, not independently verified now**.

### Transformations, missingness, and label scales

`src/xai_gat_dta/data/preprocess.py:99-113` checks shape/non-finite values and observed count, rejects non-positive DAVIS values, computes `9.0 - log10(raw)` for DAVIS and copies raw KIBA values. NaNs are omitted from observed-pair enumeration by `np.where(~np.isnan(matrix))`; they are not mapped to negative labels. The processed schema retains both `affinity_raw` and transformed `affinity` (`:164-193`). This is appropriate: DAVIS pKd and KIBA score are distinct scales and are not pooled as a common target.

The EDA code summarizes only the development labels (`src/xai_gat_dta/data/eda.py:23-24,56-65`) and the status report records DAVIS development mean 5.4515 / median 5.0 pKd and KIBA mean 11.7201 / median 11.5089. The JSON EDA artifacts are the source for full quantiles. DAVIS’s concentration at the assay floor should be made explicit in all eventual metric interpretation; a low RMSE alone can be misleading for this distribution. Never turn unknown pairs into non-interactions.

### IDs, structures, sequences, and split checks

`ordered_entities` rejects duplicate/empty IDs and invalid values (`preprocess.py:68-72`); `decode` requires matrix shape to match insertion-ordered entity maps (`:99-104`). `splits.py:11-25` validates exactly five development folds plus a test fold, nonempty integer indices, range, disjointness, and complete coverage. `splits.py:28-70` hashes ordered pair IDs, raw values, labels, and compares entity order, matrix, folds, and pair-label hashes between source copies. `preprocess.py:101` uses observed row-major coordinates, preserving the benchmark’s index semantics. These are strong safeguards against split-index drift.

EDA canonicalizes SMILES with RDKit, reports invalid SMILES, duplicate canonical structure excess, duplicate sequences, nonstandard residues, lengths, and pairwise entity overlaps (`eda.py:26-75`). `docs/PROJECT_STATUS.md` records zero invalid SMILES, 63 excess sequence IDs and one sequence with nonstandard residues for DAVIS, and 43 excess canonical ligand IDs for KIBA. The audit artifacts should be consulted for the specific IDs/overlap details; the summaries alone do not say whether duplicate structures or sequences cross partitions at the sample level. In the primary random-pair protocol, entities can legitimately recur across folds; this means it is not a cold-drug/cold-target generalization benchmark. Alias overlap should be disclosed and separate cold-start splits, if added, must be clearly labeled supplementary.

The audit design appears to preserve the original five development folds and fixed test fold, rather than generating new random partitions. In the current data command, test membership is incorporated for integrity and EDA overlap summaries, but label distribution summaries are development-only. No model exists to use test values for checkpoint selection. Future training must not choose checkpoints or hyperparameters using test labels.

### License and use status

`configs/benchmarks.json` marks both datasets `research_use_status: unresolved` and `derived_bundle_license: unresolved`. DAVIS original terms are recorded as not stated; cite the original study and the Turku page, but do not infer an open license. KIBA’s original Zenodo deposit is CC BY 4.0, but the exact DeepDTA/GraphDTA benchmark bundle has filtered/transformed records and fold files whose terms are separately unresolved. The data CLI enforces this review gate (`src/xai_gat_dta/data/cli.py:15-17`). Resolve institutional/rights-holder use and redistribution conditions before relying on these local copies for experiments or distributing them. Attribution must include the relevant original research and benchmark repositories; KIBA CC BY use requires its attribution terms for the original Zenodo deposit.

### Reproducibility and integrity limits

The configuration and manifests provide pinned revisions, exact file hashes, byte sizes, and source tree IDs; `preprocess.py` avoids executing the legacy pickle and accepts a narrowly specified ndarray wire layout (`:18-65`); exports use safe NumPy arrays with `allow_pickle=False` (`:142-150`) and conflict-check existing outputs (`:195-203`). Documentation claims a byte-level comparison against both pinned sources, but this audit did not recompute it. The existing `reports/data/*_audit.json` and source manifests should be retained as provenance artifacts, and a future environment should rerun the read-only checks before training.

## D. Implementation Status Matrix

| Component | Status | Evidence / File Path | Problems | Required Work |
|---|---|---|---|---|
| Molecular graphs | MISSING | `src/xai_gat_dta/data/eda.py` uses RDKit only to validate/canonicalize SMILES. No graph module in inventory. | No atom/bond tensors, edge list/attributes, stereochemical feature schema, or atom-index mapping. | Implement and test featurizer and explicit feature contract before model. |
| Graph batching | MISSING | No PyG `Data`, `Batch`, loader, or graph collator in `src/` or dependencies. | No verified offsets, graph membership vectors, or graph-level pooling inputs. | Implement batching and multi-graph index/shape tests. |
| ESM-2 | MISSING | No ESM/Transformers module or checkpoint config; only intended design in `03_MODEL_XAI_AND_EXPERIMENTS.md`. | No checkpoint/revision, tokenization, layer, pooling, residue handling, freeze status, or length policy. | Pin model + preprocessing; define long-sequence and unknown-residue policy. |
| Embedding cache | MISSING | No embedding/cache module or cache metadata in source inventory. | No unique-protein caching or invalidation. | Cache by sequence and full model/preprocessing fingerprint; generate per unique sequence. |
| GraphDTA baseline | MISSING | No model or runner; references/protocol only in docs. | No GCN/GAT/GAT-GCN/GIN architecture, CNN, training, checkpointing, or reproduction evidence. | Reproduce baseline variant(s) from pinned official implementation and disclose deviations. |
| GATv2 model | MISSING | Architecture proposal in `03_MODEL_XAI_AND_EXPERIMENTS.md`; no implementation. | No `GATv2Conv`, protein projection, fusion, forward pass, or training. | Implement after graph and protein feature APIs are stable; shape and gradient checks. |
| Integrated Gradients | MISSING | No Captum or attribution source files. | No atom or residue attribution, baseline, completeness, or faithfulness evaluation. | Implement output-connected IG with atom mapping and sequence mapping, then tests. |
| Grouped SHAP | MISSING | SHAP mentioned in docs only; no code or dependency evidence. | No groups, reference distribution, masks, additivity, cost, or stability analysis. | Define meaningful perturbation and groups; add only after base model/XAI path. |
| Attribution visualization | MISSING | No renderer, attribution figure script, or exported model explanation artifact. | No molecular maps, residue heatmaps, signed scale/legend, or prediction-linked views. | Build after model and attribution outputs are stable. |
| Evaluation | PARTIALLY IMPLEMENTED | Data/split audit in `src/xai_gat_dta/data/splits.py`; protocol in `docs/EXPERIMENT_PROTOCOL.md`. | No model evaluation code, metric functions, training curves, predictions, or experimental results. | Leakage-safe train/validation/test harness; CI, MSE/RMSE, correlations, confidence/seed variability. |
| Tests | PARTIALLY IMPLEMENTED | `tests/test_data.py`, `tests/test_environment.py`; handoff records 40 passing CPU tests. | No model, graph, embedding, GPU, metric, explanation, faithfulness, or leakage tests. Current audit did not rerun tests. | Add synthetic unit/integration tests across every new component, keeping CI checkpoint-free. |

## E. Scientific and Technical Problems

1. **Training is blocked by data-use governance.** The local benchmark files exist, but unresolved status is explicit and all data CLI operations are gated. Starting benchmark training before resolving terms would bypass a project-level governance condition.
2. **There is no trainable model stack.** GraphDTA and GATv2 are design targets only. There is no forward pass to inspect for tensor shape, gradient flow, initialization, attention configuration, parameter count, GPU behavior, or stability.
3. **The current project cannot generate ESM embeddings.** No checkpoint or revision is selected in executable config, and no tokenization/pooling/masking implementation exists. Do not assume the documented candidate checkpoint is already implemented.
4. **Long proteins are a material unresolved issue.** DAVIS and KIBA contain long kinase sequences; the status EDA already reports nonstandard residues, and the project protocol itself calls out sequences over 1,000 residues. Standard ESM-2 context windows are finite. The intended model needs explicit measurement of maximum input length and deterministic overlapping-window/chunk aggregation (or a documented, justified truncation policy that reports coverage); silent truncation would make residue attribution incomplete and change input representation. No sequence lengths or policy are consumed by current source beyond EDA summaries.
5. **Unknown residues need explicit handling.** EDA counts sequences outside the 20 canonical amino-acid alphabet, but no code maps `X` or other residues to model tokens, rejects them, or tracks replacements. Reported single DAVIS nonstandard sequence is unresolved at model ingestion.
6. **Dataset-scale mismatch is scientifically important.** DAVIS pKd and KIBA scores are not commensurate. Fit/evaluate separate models per dataset; do not pool labels or compare raw MSE across datasets as if units match.
7. **Random-pair splits allow entity reuse.** The fixed Setting 1 benchmark tests held-out pairs among drugs/targets generally seen in training. It does not establish cold-drug or cold-target generalization. The EDA computes overlaps, but any claimed generalization must state the protocol; cold-start tests require separate group-aware splits and retraining all comparators on the same partitions.
8. **Upstream GraphDTA protocol can contaminate test selection.** The project protocol documents that the upstream runner’s described route selects by test MSE and also discusses a validation-based route (`docs/EXPERIMENT_PROTOCOL.md`). A faithful historical reproduction and a scientifically clean comparison are different claims. Use development-fold validation for selection, seal test, and label any changed protocol as a clean reimplementation rather than exact protocol replication.
9. **Explanation semantics are not defined by attention weights.** A GAT/GATv2 attention coefficient is not, on its own, a faithful feature attribution. IG must be tied to the scalar model output and checked for completeness/convergence; atom index mapping must survive graph construction and batching. Protein-level IG on pooled vectors cannot support residue claims unless token-level embedding gradients are retained and mapped to original residue positions.
10. **Discrete molecular features complicate IG.** Interpolating one-hot atom types from an all-zero baseline traverses fractional nonchemical states. Define and justify a baseline; report completeness, stability, and perturbation faithfulness. If atom attribution is aggregated across feature channels, specify signed versus absolute aggregation and avoid conflating direction with magnitude.
11. **Grouped SHAP would be meaningless if applied to latent dimensions as independent features.** Chemical atoms/fragments and residue windows require a documented grouping and chemically/biologically valid perturbation strategy, background distribution, computational budget, additivity checks, and stability tests. None exists in executable code.
12. **No experimental claims are available.** There are no training runs, baseline comparisons, ablations, test metrics, curves, confidence intervals, or explanation faithfulness/biological validation artifacts. Published numbers cannot substitute for project reruns.
13. **Independent on-disk verification was not possible in this audit.** Existing manifests/audit outputs and project docs record earlier successful checks, but the shell had no `python` executable. Avoid describing this audit as a fresh hash/CSV round-trip pass.

## F. Missing Components

- Resolve dataset-use/redistribution status and define a permitted local workflow.
- Freeze schemas for drug graphs, protein features, model inputs, sample identity, and run artifacts.
- RDKit graph featurizer with atom/bond features, bidirectional edges, optional edge features, stereochemistry, aromaticity, invalid-input behavior, and preserved RDKit atom indices.
- PyTorch Geometric `Data`/batching/loader or an explicitly justified equivalent, with correct node offsets and graph membership.
- Pinned ESM-2 checkpoint/revision, selected layer, tokenizer, special/padding handling, frozen inference policy, device/precision/batch configuration, unknown-residue handling, and deterministic long-sequence chunk policy.
- Content-addressed embedding cache keyed on sequence digest plus checkpoint revision, tokenizer, layer, pooling, chunk policy, dtype, and code/schema version; metadata and invalidation behavior.
- Modern GraphDTA baseline implementation with separately selectable official variants (GCN, GAT, GAT-GCN, GIN), CNN protein encoder, fusion/regression head, and documented port deviations.
- Proposed GATv2 + protein representation model, separate from baseline; controlled ablations to isolate GATv2 and ESM contributions.
- Training configuration, random seeding across Python/NumPy/PyTorch/CUDA/loaders, checkpoint selection on development validation only, logging, device selection, memory/runtime tracking, and run metadata.
- Metrics: MSE/RMSE, Concordance Index with tie behavior validated, Pearson/Spearman, and R²/r_m² only when defined and appropriate; confidence/seed variability and predictions.
- Leakage-safe evaluation implementation for five development folds plus fixed test, common across baselines/proposed model.
- Model-connected Integrated Gradients for atom features and residue embeddings, baseline policy, convergence delta, feature/residue mapping, reproducibility, faithfulness, and randomization sanity checks.
- Grouped SHAP only if groups and valid masks are defined; background selection, approximation budget, additivity, explanation stability.
- Visual outputs: signed atom maps with legends and consistent scales, residue-wise sequence maps, combined prediction/explanation view, publication-resolution exports, and underlying data tables.
- Biological validation against documented structures/known interactions (e.g., PDB/PLIP and exact drug/target matching) before mechanistic claims.
- Unit/integration/smoke tests for graphs, batching, ESM masks/chunks/cache, dimensions, forward/backward pass, metrics, split leakage, attribution completeness, and visualization mapping.
- Model/ESM requirements and reproducible environment lock/pins, YAML/config management, structured logs, checkpoint/result directory policy, and user-facing run instructions.

## G. Priority-Based Implementation Roadmap

Expected file paths below are proposed destinations, not claims that those files currently exist. Each stage should be reviewed and accepted before downstream work depends on it.

### P0: Critical blockers

| Task | Objective | Dependencies | Expected files | Acceptance criteria | Verification method |
|---|---|---|---|---|---|
| P0.1 Data-use determination | Resolve allowed use and redistribution for each exact source bundle; retain source-level distinction. | Institutional/rights-holder review. | `configs/benchmarks.json`, `docs/DATA_GOVERNANCE.md` | Evidence and scope recorded; gated commands remain blocked until verified status is evidence-backed. | Independent review of original source pages, bundle terms, and config gate behavior. |
| P0.2 Reconfirm data integrity in a usable env | Re-run SHA/size/blob checks, both-source semantic equality, processed-row references, raw/label conversion, and folds. | P0.1 for any use beyond integrity audit; Python environment with current project deps. | Existing `reports/data/*` outputs only if deliberate regeneration is later authorized; audit scripts/tests | Every raw file matches pins; processed data points to matching matrix cells; no duplicate/missing split indices; expected counts reconciled. | Run existing audit/test entry points after permission and compare regenerated artifacts; no ad hoc data edits. |
| P0.3 Freeze experimental protocol | Pre-register clean model selection, metrics, seeds, refit epoch rule, test-use boundary, and baseline variants. | P0.2; team/instructor decision where protocol differs from upstream. | `docs/EXPERIMENT_PROTOCOL.md`, `configs/experiments/*.yaml` | One protocol applies to all models; test is never used for tuning; variants and seeds fixed before final test. | Protocol review plus split-identity/leakage tests. |

### P1: Core implementation

| Task | Objective | Dependencies | Expected files | Acceptance criteria | Verification method |
|---|---|---|---|---|---|
| P1.1 Molecular graphs and batches | Convert each SMILES into stable atom/bond tensors and batch multiple molecules safely. | P0 complete; feature schema agreed. | `src/xai_gat_dta/features/molecular.py`, `data/graph_dataset.py`; tests | Invalid structures fail/report explicitly; feature dimensions fixed; bidirectional bonds and atom mapping preserved; batch indices correct. | Synthetic molecules including aromatic, stereochemical, single-atom, and invalid examples; batch/unbatch invariants. |
| P1.2 Protein embedding pipeline/cache | Compute frozen ESM representations once per unique sequence under pinned preprocessing. | P0.3; model revision selected; P1 environment/device support. | `features/protein_esm.py`, `features/cache.py`, config; tests | Checkpoint/revision and all preprocessing in cache key; specials/padding excluded from pooling; chunk coverage explicit; unknown residue behavior explicit; repeat calls hit cache. | Token/mask fixtures, short/long sequences, cache invalidation tests, no benchmark download in CI. |
| P1.3 Evaluation/data loader contracts | Make sample IDs and fold membership the shared interface for all models. | P0.2/P0.3; P1.1/P1.2. | `data/dataset.py`, `evaluation/splits.py`, tests | Dataset scale preserved; test not in train/validation; model sees same ordered samples for each baseline. | Pair ID set comparisons and injected leakage failures. |
| P1.4 DeepDTA/GraphDTA baselines | Reproduce established sequence CNN and graph+protein CNN baselines with stated variants. | P1.1, P1.3; baseline specifications verified from pinned upstream. | `models/deepdta.py`, `models/graphdta.py`, `scripts/run_baseline.py` | Architecture, optimizer/loss, batch, selection, and metric deviations recorded; no test checkpoint selection in clean protocol. | Shape/backprop tests, config inspection, synthetic run; then development-only runs. |

### P2: Model improvements

| Task | Objective | Dependencies | Expected files | Acceptance criteria | Verification method |
|---|---|---|---|---|---|
| P2.1 Proposed GATv2 model | Add GATv2 graph encoder, protein projection, fusion and scalar regression output. | P1.1/P1.2/P1.3 stable. | `models/gatv2_dta.py`, config, tests | Tensor dimensions documented; residual/normalization/head/dropout choices explicit; gradients reach intended trainable parameters; frozen ESM is eval/no-grad. | Synthetic shape/device tests, backward and finite-loss checks, parameter-count report. |
| P2.2 Training and experiment tracking | Add repeatable training, validation checkpoint selection, logs, and immutable run records. | P0.3; P1.4/P2.1. | `training/`, `scripts/train.py`, `configs/experiments/` | All randomness/config/env/git/split hashes recorded; deterministic behavior within stated limits; checkpoints selected on development folds only. | Repeated seeded smoke runs, run-manifest audit, test-gate test. |
| P2.3 Ablations | Measure ESM and GATv2 contribution independently. | P2.1/P2.2; shared budgets/protocol. | `configs/experiments/ablations/*.yaml`, results scripts | CNN-protein and simpler GNN controls use same splits, tuning budget, and reporting. | Compare frozen configs/run manifests and development-fold results. |

### P3: Explainability and visualization

| Task | Objective | Dependencies | Expected files | Acceptance criteria | Verification method |
|---|---|---|---|---|---|
| P3.1 Atom/residue Integrated Gradients | Attribute actual scalar predictions to retained atom features and token-level protein embeddings. | P2.1/P2.2; stable atom/residue mappings. | `xai/integrated_gradients.py`, tests | Baseline documented; signed/absolute aggregation distinguished; completeness/convergence delta reported; residue index excludes special tokens and respects chunk offsets. | Completeness fixtures, step convergence, randomization sanity check, top-vs-random perturbation on development subset. |
| P3.2 Grouped SHAP decision/implementation | Decide based on compute/valid group masking, then implement meaningful groups if practical. | P3.1; background and masks predefined. | `xai/grouped_shap.py`, config/tests (if pursued) | Groups correspond to atoms/fragments or declared sequence windows; additivity and stability reported; invalid chemistry handling explicit. | Small exact/synthetic fixture, additivity checks, repeated-background stability/cost report. |
| P3.3 Visualization | Produce prediction-linked, signed atom/residue maps and auditable exports. | P3.1; model prediction/run identity available. | `visualization/`, `scripts/render_explanations.py` | Figures include legend/units/scale and run/sample IDs; atom mapping correct; no illustrative-only panel represented as model output. | Mapping fixtures, figure inspection, artifact-manifest check. |

### P4: Final validation and documentation

| Task | Objective | Dependencies | Expected files | Acceptance criteria | Verification method |
|---|---|---|---|---|---|
| P4.1 Full locked benchmark evaluation | Train/validate all declared models on both datasets and evaluate fixed test only after choices are frozen. | P0–P2 complete. | `evaluation/`, `reports/results/` | Report MSE/RMSE/CI/correlations as appropriate, per-seed results and variability, curves and exact split/config hashes. | Independent result-manifest and leakage audit; test labels opened once per declared final model/seed. |
| P4.2 Explainability validation | Quantify faithfulness, stability, and biological plausibility; report coverage and limitations. | P3 complete; held-out XAI protocol frozen. | `reports/xai/`, validation scripts/docs | Top-k vs random/bottom perturbations, randomization checks, seed stability, and matched biological validation where feasible. | Predeclared evaluation and independently inspectable mapping/provenance. |
| P4.3 Reproducibility handoff | Document permitted data setup, environment, commands, outputs, and limitations. | All previous stages. | `README.md`, docs, manifests | Clean checkout reproduces synthetic and permitted benchmark workflows; no hidden checkpoint/data assumptions. | Fresh environment smoke reproduction and audit of every reported number to artifacts. |

## H. Recommended Architecture

1. **Governed benchmark layer:** retain the pinned raw snapshots and schema-v1 processed tables, with benchmark-specific pKd/KIBA labels, source identity, immutable sample index, original fold ID, and source/hash manifest. Keep each benchmark separate. Continue to block data operations until usage status is resolved.
2. **Feature layer:** create a deterministic RDKit graph per unique canonical/input entity with a versioned atom/bond schema and preserved atom order. Create frozen ESM-2 residue embeddings once per unique sequence, excluding padding/special tokens from pooling. For long proteins, use deterministic overlapping windows, aggregate overlapping residue embeddings with recorded coverage, and preserve original sequence-position indices. Cache each feature with a full preprocessing fingerprint.
3. **Shared sample loader:** join drug graph and protein embedding by stable drug/target IDs, not positional array ordering. Batch graphs with explicit graph membership and collate protein vectors/sequence maps. Keep labels and fold metadata out of feature generation.
4. **Baseline models:** implement DeepDTA and GraphDTA variants independently, with the graph and CNN components visible in code. Match the pinned upstream methodology where claimed, document porting differences, and apply the clean validation-only protocol consistently.
5. **Proposed model:** GATv2 molecular graph encoder → graph readout; frozen ESM residue/sequence representation → trainable projection; concatenate or otherwise predeclare fusion → compact MLP → one unconstrained scalar regression output. Add residual/normalization/dropout only as explicit config choices. Do not claim novelty until targeted literature review establishes it.
6. **Training/evaluation:** separate development runs from final test evaluation; use the five development folds as train/validation rotations, freeze tuning and epoch rule, refit using development only, and evaluate the fixed test once per predeclared seed. Save predictions and complete run manifests. Report pair-random benchmark results as pair-random, not cold-start.
7. **XAI:** compute IG on actual model input tensors with fixed topology and explicit baselines; aggregate atom features to RDKit atoms and residue vectors to original residue indices. Check completeness, stability and feature-removal faithfulness. Add grouped SHAP only with valid masks and meaningful groups. Render signed maps from stored attribution arrays tied to run/sample/prediction identifiers.

## I. Reproducibility Checklist

- [ ] Determine allowed use and redistribution terms for the exact DAVIS and KIBA benchmark bundles; preserve citations and attribution.
- [ ] Confirm raw files against pinned Git revisions, sizes, blob IDs, and SHA-256 values.
- [ ] Regenerate/verify processed labels, entity order, stable pair IDs, raw values, fold memberships and processed-file hashes.
- [ ] Document missingness as unmeasured, never negative; retain DAVIS pKd and KIBA score as separate scales.
- [ ] Record invalid/duplicate structures, duplicate target sequences, unknown residues, sequence-length distribution, and alias overlap.
- [ ] Pin Python, PyTorch, CUDA, PyG, RDKit, Transformers/ESM, Captum, and optional SHAP versions plus hardware/driver details.
- [ ] Pin ESM checkpoint revision, layer, tokenizer, pooling, special/padding masks, unknown-residue rule, long-sequence chunk policy, precision, and cache schema.
- [ ] Record molecular feature schema and all category vocabularies, stereochemistry/aromaticity behavior, invalid-SMILES policy, and atom-index mapping.
- [ ] Seed Python, NumPy, PyTorch, CUDA and data loaders; record deterministic-kernel caveats and each seed.
- [ ] Keep source commit, config hash, data/split hashes, model variant, optimizer, LR, batch size, loss, epochs, checkpoint-selection rule, parameters, runtime and memory in every run manifest.
- [ ] Keep development validation separate from the fixed test fold; do not tune variants, explanations, or thresholds on test results.
- [ ] Report sample counts and metric definitions/tie handling for MSE, RMSE, CI, Pearson/Spearman, and any additional metric.
- [ ] Include per-seed results, uncertainty/variability, training curves, baselines, ablations, failures and deviations.
- [ ] Validate IG completeness/convergence, randomization sanity, perturbation faithfulness, and explanation stability.
- [ ] Validate molecular rendering and residue positions against raw inputs; keep signed scales and legends consistent.
- [ ] Record background and coalition/mask policy, group definitions, additivity and compute cost for SHAP.
- [ ] For biological validation, record exact compound identity, target accession/sequence mapping, PDB chain/ligand, structure quality, atom mapping, coverage, denominators and limitations.
- [ ] Reproduce results from a fresh documented environment and link every reported number to saved predictions and manifests.

## J. Final Assessment

1. **What can I reuse?** The pinned-source provenance/config structure, guarded data CLI, safe legacy matrix decoder, DAVIS/KIBA transformation logic, ordered entity and fold handling, processed schema, existing aggregate audits/EDA, and current data/environment tests. Reuse the project protocol and XAI requirements as design documents, not evidence of implementation.
2. **What needs fixing?** Resolve dataset-use status; rerun data integrity and processed export checks in an available Python environment; formalize feature schemas, long-sequence handling, unknown residue mapping, cache identity, training protocol, and entity overlap disclosures before model claims.
3. **What needs to be built from scratch?** Molecular graph tensors/batching, ESM-2 inference/cache, all GraphDTA/DeepDTA models and runner, GATv2 model/trainer, evaluation and metrics, Integrated Gradients, grouped SHAP (if feasible), attribution renderers, model/XAI tests, and experimental results.
4. **What should I implement first?** First resolve the documented data-use gate and freeze the validation-only protocol. Then establish graph/protein feature interfaces and tests, implement/cache features, and build baseline/evaluation plumbing before the proposed model. This prevents an unverified representation or leaked model selection from becoming the foundation.
5. **Biggest scientific risks?** Unresolved data rights; test-set selection leakage inherited from a possible upstream reproduction path; overclaiming cold-start generalization from pair-random splits; ESM silent truncation/unknown-residue handling; label-scale conflation; highly censored/floored DAVIS labels; and treating attention or latent-dimension SHAP as atom/residue causal evidence.
6. **Ready for model training?** **No.** There is no model implementation, and benchmark processing is governed by unresolved use status. Even after permission, first rerun the integrity and leakage-safe protocol checks.
7. **Ready for explainability experiments?** **No.** There is no trained model, attribution method, atom/residue mapping, visualization, or faithfulness validation.

### Terminal summary

The data foundation is present and carefully specified, with pinned sources, processed datasets, split audits, and EDA artifacts. The primary blockers are unresolved dataset-use status and the absence of all graph/model/ESM/XAI/evaluation code. The project is not ready for training or explainability experiments. This audit did not independently rerun hashes or tests because no `python` executable is available in the current shell.

### External source references

- [GraphDTA repository](https://github.com/thinng/GraphDTA) and [GraphDTA paper](https://pubmed.ncbi.nlm.nih.gov/33119053/)
- [DeepDTA data README](https://github.com/hkmztrk/DeepDTA/blob/master/data/README.md)
- [DAVIS research data page](https://staff.cs.utu.fi/~aatapa/data/DrugTarget/)
- [KIBA Zenodo record 5105698](https://zenodo.org/records/5105698)
