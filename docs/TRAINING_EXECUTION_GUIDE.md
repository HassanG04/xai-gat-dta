# Manual Training and Experiment Execution

This guide uses the existing project-local `.venv`, CUDA PyTorch installation, benchmark authorization guard, Setting 1 data pipeline, training CLIs, and local ESM-2 checkpoint. It prepares and organizes runs; no experiment is launched by repository setup or testing commands.

## Authorization gate — required first

DAVIS and KIBA are authorized for the recorded private-repository scope in `configs/benchmarks.json`. The original email remains outside Git. Every dataset stage verifies `HassanG04/xai-gat-dta` with authenticated `gh repo view` in PowerShell, and the Python gate repeats that check immediately before benchmark access. Both fail closed if identity, authentication, or private visibility cannot be confirmed. The use permission does not resolve the source-license fields or permit public data/weight distribution, cloud upload, or external publication.

The runner does not change authorization settings and does not download datasets or ESM weights. Keep confidential correspondence outside Git.

## Current implementation interfaces

`scripts/train.py` accepts dataset, development fold, model, output, config, and optional epoch/patience/batch-size/learning-rate/seed overrides. `scripts/run_cv.py` has no resume option; the PowerShell runner instead launches the actual `train.py` CLI per fold and skips a fold only when its checkpoint, history, and validation metrics are present. Partial folds are preserved and cause a safe stop. The training engine has no mid-epoch or optimizer-state resume support.

`scripts/refit.py` uses the median selected best epoch from five completed development folds. `scripts/evaluate.py` evaluates the fixed test partition only from the resulting `final.pt`. `scripts/explain.py` supports GATv2 Integrated Gradients and optional grouped permutation SHAP; it generates molecular/protein visualization files. Explanations are restricted to GATv2 by the current CLI.

The processed data interface is `data/processed/v1/<dataset>/`; pinned raw source snapshots are expected under `data/raw/<source>/<revision>/<dataset>/`. The `DatasetVerification` stage runs `audit_splits.py`, `preprocess_data.py`, `run_eda.py`, and `verify_processed_benchmark.py`. It checks source SHA-256 pins, cross-source equality, Setting 1 split hashes and counts, processed entity pairing, duplicate/missing pairs, and aggregate molecular/protein quality. It does not modify raw benchmark files. EDA and verification summaries contain aggregate metadata only.

## Configurations

- `configs/experiment_pilot.json`: seed 17, batch size 32, three epochs, patience 3, learning rate 0.0005, Adam and MSE through the existing training engine; CUDA is selected automatically when available. ESM-2 is frozen and uses the pinned 480-dimensional residue representation, 1000-residue chunks, 128-residue overlap, batch size 2, and FP16 on CUDA.
- `configs/experiment_full.json`: same model and preprocessing settings, with a maximum of 100 epochs and patience 15.

These values match the existing trainer and model configuration keys. Review pilot duration and peak memory in `nvidia-smi` before accepting batch size 32. If you change full settings after pilots, record the decision and freeze the config before full cross-validation. Keep model settings and label scales dataset-specific in analysis; DAVIS pKd and KIBA scores are not interchangeable.

## Start PowerShell

From the repository root in Windows PowerShell:

```powershell
Set-Location F:\AI\Ran_Project\xai-gat-dta
$RunId = 'davis-experiment-01'
```

Run a non-data environment check first:

```powershell
./scripts/run_all_experiments.ps1 -Stage Environment -RunId $RunId
```

It checks Python package imports, `pip check`, CUDA 12.8, the expected Torch version, and the local ESM metadata file. It does not load model weights. This preparation verified Python 3.14.11, Torch 2.11.0+cu128, CUDA 12.8, PyG 2.8.0, RDKit 2026.09.3, SciPy 1.18.1, Transformers 4.57.1, Captum 0.9.0, SHAP 0.54.1, and CUDA availability on the RTX 3070 Ti Laptop GPU.

## Run only DAVIS or only KIBA

The following command performs a fresh private-repository check immediately before each dataset audit/access:

```powershell
./scripts/run_all_experiments.ps1 -Stage DatasetVerification -Dataset davis -RunId $RunId
./scripts/run_all_experiments.ps1 -Stage ExtractEmbeddings -Dataset davis -RunId $RunId
```

For KIBA, replace `davis` with `kiba`. Dataset verification runs the pinned split audit and preprocessing integrity checks. ESM extraction processes unique target sequences through the persistent cache. The runner does not access the other dataset when a single dataset is selected.

For both authorized datasets, use `-Dataset all`. The PowerShell process requires a working authenticated `gh` session and confirms the exact repository identity and `isPrivate: true`; each Python data operation makes the same check again. Do not run this stage in an environment that cannot access the authenticated GitHub CLI session.

## Short development-only pilots

Pilot commands use development fold 0 only, write under the selected run ID, and refuse to overwrite an existing pilot directory:

```powershell
./scripts/run_all_experiments.ps1 -Stage Pilot -Dataset davis -Model graphdta-gat -RunId $RunId
./scripts/run_all_experiments.ps1 -Stage Pilot -Dataset davis -Model gatv2 -RunId $RunId
```

Run KIBA pilots by substituting `-Dataset kiba`. These are synthetic engineering/training pilots on the authorized benchmark's development fold, not scientific benchmark results. Inspect finite losses, validation output, wall time in `outputs/experiments/<RunId>/logs/commands.jsonl`, and GPU memory before freezing the full configuration.

## Five-fold development cross-validation

Run each architecture separately:

```powershell
./scripts/run_all_experiments.ps1 -Stage CrossValidation -Dataset davis -Model graphdta-gat -RunId $RunId
./scripts/run_all_experiments.ps1 -Stage CrossValidation -Dataset davis -Model gatv2 -RunId $RunId
```

Substitute `kiba` for KIBA. The fold runner uses the frozen full configuration and validation-only checkpoint selection. A fold is considered complete only if `best.pt`, `history.json`, and `validation_metrics.json` all exist. The five-fold summary is created only from all five fold records.

### Resume behavior

There is no mid-epoch or optimizer-state resume. To continue a partially completed five-fold run with the same run ID, rerun the exact CrossValidation command. Fully completed folds are skipped. If a fold directory exists but lacks a complete checkpoint/history/metrics set, the runner stops and preserves it; it will not overwrite that partial directory. Inspect that fold, then use a new run ID for a clean rerun if needed. Do not claim the interrupted fold resumed.

The complete `All` stage is not resumable as a whole because completed pilot/refit/test outputs are deliberately protected from overwrite. Resume only the unfinished safe stage explicitly.

## Refit and independent test evaluation

After all five CV folds for that dataset and model are complete:

```powershell
./scripts/run_all_experiments.ps1 -Stage Refit -Dataset davis -Model graphdta-gat -RunId $RunId
./scripts/run_all_experiments.ps1 -Stage Evaluate -Dataset davis -Model graphdta-gat -RunId $RunId
```

Repeat for `gatv2` and/or KIBA. Refit uses the median of the five development validation-selected best epochs. Test metrics are calculated once from the final checkpoint and must not guide tuning, model choice, seed selection, or refitting.

## Integrated Gradients, grouped SHAP, and visualization

The current explanation CLI uses a deterministic sample index: if `-SampleIndex` is omitted, the runner selects the smallest sample index in the processed fixed test CSV. This selection is only for post-evaluation explanation, never model selection. Explanations run only for the trained GATv2 checkpoint.

```powershell
./scripts/run_all_experiments.ps1 -Stage IntegratedGradients -Dataset davis -RunId $RunId -IgSteps 128
./scripts/run_all_experiments.ps1 -Stage GroupedSHAP -Dataset davis -RunId $RunId -IgSteps 128 -ShapMaxEvals 128
```

`Visualize` runs the same integrated explanation pipeline with grouped SHAP enabled; generated figures include molecule atom/bond and protein residue attribution maps. Each stage writes to a distinct output directory and refuses to overwrite it.

## Compare runs and generate the final report

```powershell
./scripts/run_all_experiments.ps1 -Stage Comparison -Dataset all -RunId $RunId
./scripts/run_all_experiments.ps1 -Stage Report -Dataset all -RunId $RunId
```

The comparison CLI keeps missing results missing. The report generator reads only files that exist, lists missing evaluations, reports the authorization status recorded in configuration, and refuses to overwrite `reports/FINAL_EXPERIMENTAL_REPORT.md`.

## One explicitly invoked full authorized pipeline

This command runs verification, cached ESM extraction, and both development pilots, then pauses in PowerShell for review. Inspect pilot validation outputs and `nvidia-smi`, adjust and freeze `configs/experiment_full.json`, then type `CONTINUE` to proceed to five-fold CV, refits, one-time fixed-test evaluations, GATv2 explanations, comparison, and report generation. The full configuration is snapshotted under the run directory and later changes are rejected:

```powershell
./scripts/run_all_experiments.ps1 -Stage All -Dataset davis -RunId $RunId
```

Use `-Dataset kiba` for KIBA. Use `-Dataset all` only if both exact bundles are authorized. The all-stage run is long and is intentionally started only by this explicit command. It stops at the first failed subprocess and preserves outputs already completed. A later invocation with the same run ID reuses complete pilot outputs; an incomplete pilot or fold causes a safe stop. Existing successful outputs are never silently overwritten.

## Monitoring and stopping

In another PowerShell window:

```powershell
nvidia-smi -l 2
```

Stop monitoring with Ctrl+C. To stop an active experiment, press Ctrl+C in the training window and wait for Python to exit. Best checkpoints from completed epochs are retained, but a killed fold is not considered complete and cannot resume mid-epoch. The script transcript and command log are under `outputs/experiments/<RunId>/logs/`.

## Artifact locations and handling

- Persistent ESM embeddings: `artifacts/esm_cache/` (ignored by Git).
- Pilot, fold, refit, test, explanation, comparison, and logs: `outputs/experiments/<RunId>/` (ignored by Git).
- Final aggregate report: `reports/FINAL_EXPERIMENTAL_REPORT.md` after the Report stage.
- Model checkpoints and benchmark files must remain local unless separate rights explicitly permit distribution. Never add `data/data/`, processed rows, embedding caches, checkpoints, or private authorization correspondence to Git.

## Current blockers and limits

1. Dataset audit and processed verification must be run from the authenticated Windows PowerShell environment. This isolated workspace cannot use that GitHub CLI credential store, so it must not access benchmark files.
2. No training was run. No pilot duration, training metrics, GPU training-memory measurement, CV result, test result, or XAI result is claimed here.
3. No mid-epoch resume is implemented. CV fold-level skipping is the only resume behavior provided by the PowerShell runner.
4. Full training uses the existing trainer's Adam/MSE configuration and automatic CUDA selection. No new device, loss, or optimizer CLI flags were invented.
