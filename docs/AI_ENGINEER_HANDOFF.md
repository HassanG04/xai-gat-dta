# AI and explainability engineer handoff

## Current status update

The handoff below is a historical snapshot and is superseded by the current implementation and verification in `docs/AI_IMPLEMENTATION.md` and `reports/AI_IMPLEMENTATION_REPORT.md`. Molecular graph construction, GraphDTA-GAT, proposed GATv2, ESM-2, training/evaluation, IG, grouped SHAP and visualizations have since been implemented. The pinned ESM-2 checkpoint is stored under `models/esm2_t12_35M` and was validated on synthetic sequences with CUDA. Benchmark use remains blocked by the unchanged DAVIS/KIBA research-use gate.

Both molecular builders preserve the caller's original SMILES in `Data.smiles`, store the canonical isomeric string in `Data.canonical_smiles`, and build graph nodes/edges from the RDKit molecule reparsed from that canonical string. Node row `c` is canonical graph order; `canonical_to_input_atom[c]` maps it to the RDKit atom index in the original parsed input. Thus GraphDTA's original canonicalization and the proposed GATv2 canonicalization use the same documented atom-order mapping contract while retaining distinct feature schemas.

## Handoff state

The repository is ready for an engineer to begin implementation review and synthetic interface work. The data audit, preprocessing code, aggregate reports, dependency checks and CPU tests are present on `main` at the handoff revision. Real benchmark training remains gated by the dataset-use determination recorded in `docs/DATA_GOVERNANCE.md`.

The current repository is a P0 and P1 implementation. The six requested engineering workstreams are specified in `03_MODEL_XAI_AND_EXPERIMENTS.md`, but their production modules and training entry points have not yet been implemented.

## Workstream status

| Workstream | Current state | Engineer starting point |
|---|---|---|
| Molecular graphs | RDKit validity and canonicalization checks exist in the data pipeline. No graph feature or batching module exists. | Add `src/xai_gat_dta/features/molecular.py` and shape tests. Preserve RDKit atom indices and define node and edge feature schemas before training. |
| ESM-2 embeddings | No ESM dependency, checkpoint cache or embedding module is present. | Add a pinned model configuration, frozen inference module, sequence hashing and deterministic long-sequence policy. Add synthetic tests without downloading a checkpoint in ordinary CI. |
| GraphDTA implementation | No baseline model or baseline runner exists. The upstream GraphDTA source and protocol are documented. | Implement a modern PyTorch version under `src/xai_gat_dta/models/graphdta.py` and `scripts/run_baseline.py`. Record any porting differences and validate against the clean validation protocol. |
| Proposed GATv2 model | Architecture requirements are documented. No model, trainer or configuration exists. | Implement the graph encoder, protein projection, fusion head and regression output after the baseline interfaces are stable. |
| SHAP and Integrated Gradients | Neither attribution method is implemented. Captum and SHAP are not in the current CPU data requirements. | Implement Integrated Gradients first with completeness checks. Add grouped SHAP only after its masking and background policy is specified and tested. |
| Attribution visualization | No attribution runner, molecule renderer or aggregate figure exists. | Preserve the RDKit index mapping and produce auditable atom-level outputs plus publication figures after faithfulness tests are defined. |

## Required first engineering milestone

Create a feature branch for the model stack with the following reviewable outputs.

1. A dependency and environment note for PyTorch, PyTorch Geometric, Transformers, Captum and optional SHAP on CPU.
2. Synthetic graph, protein embedding and fusion shape tests that run without benchmark data or model checkpoints.
3. A clean baseline interface that consumes the existing processed schema and refuses unfrozen test evaluation.
4. A configuration record for the ESM-2 revision, pooling policy, sequence length policy, seed and device.
5. A small attribution fixture with a completeness or convergence check and a preserved RDKit atom mapping.

Do not add raw benchmark files, row-level processed records, checkpoints, credentials or downloaded model caches to Git. Keep outputs under ignored paths and record hashes and configuration IDs in aggregate reports.

## Existing validation

The current data implementation has 40 passing CPU tests. Ruff and `pip check` pass in the prepared environment. The repository contains source pins, file manifests, split audits and aggregate EDA for DAVIS and KIBA. GitHub Actions passed on `main` commit `4053991` in [CPU checks run 48780851696](https://github.com/HassanG04/xai-gat-dta/actions/runs/48780851696).

