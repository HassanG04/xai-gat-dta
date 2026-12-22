# Local execution

Only the CPU software checks and synthetic notebook are available here. Benchmark commands require a successful [private repository check](DATA_GOVERNANCE.md).

Use a fresh Python 3.14 environment at the project root and install the CPU stack below. The optional GPU overlay requires compatible hardware and a separate environment.

~~~sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-ai.txt -r requirements-xai.txt -r requirements-dev.txt -r requirements-notebook.txt
python -m pip install -e . --no-deps
python -m pip check
python -m ruff check .
python -m pytest -q
python scripts/verify_notebook.py
~~~

Use your local Jupyter client with this kernel. The self-contained hosted demo needs none of the private files. Regenerate the notebook with python scripts/build_notebook.py after changes to the modules.

## Private-only workflow

Authenticate GitHub CLI on the local machine. The guard checks the recorded scope and live repository identity and visibility. A failure blocks access. For an existing private dataset directory outside the checkout set XAI_DATA_PARENT to the parent of data. Bootstrap only when starting without files, in the project root.

~~~sh
python scripts/bootstrap_data.py --dataset all
python scripts/audit_splits.py --dataset all
python scripts/preprocess_data.py --dataset all
python scripts/run_eda.py --dataset all
python scripts/verify_processed_benchmark.py
python scripts/check_inputs.py all
~~~

After review, choose a single stage at a time in the notebook or CLI. For Setting 1 use python scripts/setting1.py davis cv, then refit after selection, then test after freezing. Repeat separately on kiba. For an approved TCBB mapping use python scripts/tcbb.py davis prepare, then fit, test and explain in separate runs. The notebook maps the TCBB audit and cv controls to prepare and fit. TCBB has no full-development refit. Use a dedicated workspace for each experiment and preserve completed outputs.

For local notebook explanations place a cases.json array under artifacts/PROTOCOL/DATASET. Each record must give sample_index and evidence (local JSON path). See [the mapping contract](MODEL_IMPLEMENTATION.md). Do not save executed local notebooks or row-level outputs in Git. Manual evaluation requires a matching refit receipt. All prior experimental artifacts are excluded from these runs.

## Recovery after a power loss

The development runner uses one GPU and rotates through the original four training folds and one validation fold per job. It requires a Git checkout, the pinned CUDA wheel, a local authenticated GitHub CLI and a verified private repository. The interrupted run under `artifacts/gpu-dev/development` had saved best model weights only. Keep it immutable. The new runner retains only jobs with a verified completion receipt. It restarts unfinished legacy jobs from random seed 42. It has no final evaluation step.

In this workspace use PowerShell at the repository root. The data directory lies two levels above the active checkout. For another checkout set XAI_DATA_PARENT to the actual parent of data. Confirm GitHub CLI access before running. Keep all tokens out of scripts and notebooks.

~~~powershell
$env:Path = (Resolve-Path '.venv/tools/bin').Path + ';' + $env:Path
$env:XAI_DATA_PARENT = (Resolve-Path '..\..').Path
$env:PYTHONPATH = (Resolve-Path 'src').Path
gh auth status
gh repo view HassanG04/xai-gat-dta --json nameWithOwner,isPrivate,url
~~~

If needed, use `gh auth login --web -h github.com` locally. The following is the **first** launch with the prior run available. It refuses an existing destination. Omit `--retain` for a clean, unrelated development run in a new output directory.

~~~powershell
.venv\gpu\Scripts\python.exe -u scripts/development_gpu.py --retain
~~~

After a later shutdown, use this command only when the recovered job has stopped. Preserve its manifest, source folder, configuration, code and all recovery files. Make sure there is no STOP or PAUSE marker.

~~~powershell
.venv\gpu\Scripts\python.exe -u scripts/development_gpu.py --retain --resume
~~~

The new dashboard is `artifacts/gpu-dev/recovered/index.html`. Each active job saves its first 32 batches, then saves at multiples of 256 batches within an epoch and after each complete epoch. The recovery files store the model, optimizer, CPU and CUDA random state, shuffle position, accumulated loss, best weights and early-stopping counter. An unexpected shutdown can lose work since the previous save. Replaying CUDA operations can produce numerical differences. A lock prevents two recovery processes from sharing one destination. Check the timestamp because a saved HTML page cannot detect loss of power.

For local explanation diagnostics on the static pre-shutdown checkpoints use a new ignored destination.

~~~sh
python scripts/development_explanations.py --source artifacts/gpu-dev/development --output artifacts/xai-development-v1
~~~

The script takes the lowest sample index in development fold 0 for each dataset and compares the three unmodified checkpoints on that example. It saves input-specific artifacts privately. This check does not supply experimental contact evidence. Keep the output of `scripts/diagnose_regression.py` in the authorized local environment.

## Matched full-data GPU comparison

The full-data study launched on 16 December uses the original development
budget of up to 50 epochs, patience 8, batch size 32 and seed 42. Fold 0
supplies validation. Folds 1–4 supply all training rows. There are three
new jobs per dataset. The labels `readout`, `mean` and `readout-mean`
indicate final-layer dropout, training-mean initialization and both changes,
respectively. All feature weights start fresh. Only the mean variants
initialize the output bias with training labels. No correction is applied
after training. All jobs optimize MSE using AdamW with learning rate 0.0005.

Use the authenticated local setup above. For a fresh repeat use a new output
name. The following command identifies the original invocation.

~~~powershell
.venv\gpu\Scripts\python.exe -u scripts/development_gpu.py --gatv2-study --references artifacts/gpu-dev/recovered --output artifacts/gatv2-study/full-f0-s42
~~~

If interrupted, append `--resume` to that same command after confirming the
worker stopped. Preserve the exact code revision, environment, data and
reference directory. Never run the fresh command over an existing study.

Open `index.html` in the new output directory for progress and the best
validation RMSE differences. A negative difference means the new job has
lower error. The comparison uses the completed GraphDTA-GAT, AttentionDTA
and unmodified GATv2-CNN runs. The runner verifies reference configuration,
fold hashes, history and checkpoint digests. It reads no benchmark test
partition and imports no reference weights. Each job appears in
`comparison.json` after its first full validation. Compare first epochs
using `first_epoch_rmse` and reserve best-to-best conclusions until each
job finishes. Per-job histories also contain MAE, MSE and concordance.
Keep intermediate files and weights local. This single fold and seed do
not establish multi-seed cross-validation or independent test performance.
