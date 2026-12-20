# Scratch regression revision · 20 December 2026

The [study report](../reports/FINAL_EXPERIMENTAL_REPORT.md) and
[review guide](../SUBMISSION_README.md) describe the submission candidate.
The original plans and historical milestones below do not establish completion
of the separate published protocols or the planned architectural ablations.
Use the aggregate-only deck for private review. The presentation with individual
maps remains on the authorized device.

## Repeated development evaluation

The [90-fit study](REPEATED_DEVELOPMENT.md) finished on the local GTX 1660
SUPER. All 90 selected checkpoints, histories and aggregate scores passed
verification. The [results](DEVELOPMENT_RESULTS.md) include the sensitivity
analysis and document the differences from the published baselines.
The [explanation audit](EXPLANATION_RESULTS.md) checked 90 trained cases,
90 randomized controls and 18 structural comparisons. Masking the top
groups changed predictions more than the random mask in 78 of 90 comparisons.
The structural panel yielded two DAVIS examples for one target and no
exact KIBA match. Per-case maps and the editable slides remain local.
The separate TCBB evaluation, independent contact mapping review and
instructor acceptance of any reproduction differences remain unresolved.
The fixed tests remain sealed. The sections below describe earlier stages.

## Architecture selection history

The [GATv2-CNN investigation](DEVELOPMENT_DIAGNOSTICS.md#gatv2-cnn-investigation-16-december-2026)
found systematic underprediction on both datasets. A training-only bias
adjustment improved isolated development copies. A small paired CPU pilot
showed mixed results for the optional dropout change. The subsequent
GPU pilot selected final-layer dropout and training-mean initialization.

The active research design trains all three regressors from random initialization. See the [implementation](AI_IMPLEMENTATION.md), [validation protocol](EXPERIMENT_PROTOCOL.md), [local commands](TRAINING_EXECUTION_GUIDE.md) and [original private approval](DATA_GOVERNANCE.md). Previous runtime and training artifacts are historical. No prior weights or performance numbers may enter this study.

## Development recovery · 15 December 2026

[Pull request 3](https://github.com/HassanG04/xai-gat-dta/pull/3) merged at 99bed2a. The original GPU study used seed 42, training folds 1–4 and validation fold 0. All six runs started from scratch. The first machine shutdown interrupted five jobs. DAVIS GATv2-CNN had already stopped after epoch 25. The new runner verified that completed checkpoint and restarted the other five jobs in a separate folder. See the [recovery guide](TRAINING_EXECUTION_GUIDE.md).

| Pre-shutdown checkpoint | DAVIS validation RMSE (epoch) | KIBA validation RMSE (epoch) |
|---|---:|---:|
| GraphDTA-GAT | 0.6203 (29) | 0.8285 (5) |
| AttentionDTA | 0.5103 (28) | 0.5701 (8) |
| GATv2-CNN | 1.0482 (17) | 2.4702 (2) |

These are the minimum validation errors across the completed epochs of each original job. Two DAVIS jobs reached 31 epochs. All three KIBA jobs reached eight. Retain the interruption in the experiment record. Replayed jobs do not add independent seeds. No fixed test scores are available for the revised models.

A separate [training-only correction](DEVELOPMENT_DIAGNOSTICS.md) reduced RMSE on four earlier development snapshots. The study needs repeated evaluation before adopting that adjustment. Six single-example attribution checks produced 18 plots privately. Masking top-ranked groups produced a larger prediction change than the random mask in five cases. DAVIS AttentionDTA was the exception. One case per dataset cannot establish biological validity.

The [DAVIS](../reports/data/davis_processed_verification.json) and [KIBA](../reports/data/kiba_processed_verification.json) audits document input integrity and aliasing. Continue only authorized development work pending instructor agreement, TCBB authorization and verified memberships. Matched experiments, repeats, ablations, frozen evaluation, structural mapping and independent review remain open. The development slides are a draft. Do not tag or submit as final.

## Historical milestones

# Project status · 10 December 2026

## Governance review · 11 December 2026

The authoritative source review was repeated. The KIBA Zenodo record explicitly states CC BY 4.0 for the original deposit at DOI 10.5281/zenodo.5105698. The DAVIS Nature page and the University of Turku data page establish the original assay tables and citation route but state no dataset license. The pinned DeepDTA and GraphDTA trees contain no license file and describe reproduction or copying paths only. The exact five-file processed bundles used by this project therefore remain unresolved. `configs/benchmarks.json` now records source license evidence separately from derived-bundle status. The data commands remain gated, and the local raw and processed files remain outside Git. GitHub Actions verified the updated `main` commit `4053991` with the successful [CPU checks run 48780851696](https://github.com/HassanG04/xai-gat-dta/actions/runs/48780851696).

## Publication verification

GitHub accepted two ordinary pushes from the review checkout to the private origin through Git GUI. The first published `main` at `d64583f`, and the second published `feat/data-pipeline` at `de65888`. The desktop client reported success for both. `git branch -r -v` confirmed the corresponding remote-tracking commits, and `git status --short` was clean. All 40 local CPU tests passed. This status entry follows the implementation on the feature branch. Team review and the processed-bundle use determinations remain open in [issue #1](https://github.com/HassanG04/xai-gat-dta/issues/1).

## Verification before publication

Removed the agent operating contract and kickoff prompt from the workspace and both local branch tips. Updated the repository layout and third-party notice accordingly. Verified the trees using `git ls-tree -r --name-only` and ran `python -m pytest -q` (40 passed). GitHub showed an empty repository. The retry of the atomic push stopped during DNS resolution. The pending publication and review steps below still apply.

The team review is tracked in [issue #1](https://github.com/HassanG04/xai-gat-dta/issues/1).

The signed-in owner created the private repository through the GitHub web interface. GitHub confirmed the requested name was available, then displayed the Private badge and empty repository setup page. [HassanG04/xai-gat-dta](https://github.com/HassanG04/xai-gat-dta)

The root Git repository is on an unborn `main` and its metadata is read-only in this session. The writable review checkout at `outputs/review-repo` contains the scaffold on `main` (`f084e60`) and the data pipeline with its governance fix on `feat/data-pipeline` (`6dc2026` plus documentation). The checkout was clean before this status update. `git fsck --connectivity-only` passed. The path audit of both branches found no raw data, processed records, weights or credentials, and the credential-pattern scan returned no matches.

Configured the review checkout with `git remote add origin https://github.com/HassanG04/xai-gat-dta.git`. The command `git push --atomic -u origin main feat/data-pipeline` stopped locally with `getaddrinfo() thread failed to start`. No branches reached GitHub. Hosted checks and teammate review are pending. From a network-enabled Git client, run the following from the project root, verify both remote tips against the local branches, and open the data-pipeline PR for teammate review.

```powershell
git -C outputs/review-repo push --atomic -u origin main feat/data-pipeline
git -C outputs/review-repo branch -v
git -C outputs/review-repo ls-remote --heads origin
```

Rechecked the 20 cached file instances against the two original revision ZIPs, the per-source manifests and the configuration. Byte sizes, SHA-256 digests, Git blob IDs and immutable source URLs matched. Both archives lacked a root license file. The fold and EDA measurements below come from the earlier run. This verification used byte-level comparisons and synthetic tests.

The previous CLI accepted a free-text description and a link to fold instructions. Both dataset configurations now record an explicit unresolved research-use status. The four commands stop before acquisition or decoding until applicable permission for the processed bundles is documented. P1 remains open. Resume P1 when the source-specific use determination is recorded, then obtain the protocol and peer reviews before P2.

| Current command or check | Observed result |
|---|---|
| `.venv/Scripts/python -m pytest -q` | 40 CPU tests passed, including 12 new cases checking the gate before data access. |
| `.venv/Scripts/ruff check .` and `.venv/Scripts/python -m pip check` | Lint passed and installed dependencies were consistent. |
| `python scripts/{bootstrap_data,audit_splits,preprocess_data,run_eda}.py --dataset all` (four separate invocations in the venv) | Each exited 1 as expected and identified both datasets as pending research-use verification. |
| `git bundle verify outputs/xai-gat-dta.bundle` | Existing historical bundle verified, containing both branches through `f709321`. |

## Earlier implementation run

| Gate | Actual state |
|---|---|
| P0 local scaffold | Implemented. Isolated CPU environment, dependency pins, automated checks and feature-branch workflow present. |
| P0 remote and human review | Open. Workspace Git metadata rejected index writes. The independent checkout in the ignored `outputs/review-repo/` directory has a real scaffold commit on `main` and implementation on `feat/data-pipeline`. GitHub connector authentication verified. Remote creation, push, hosted CI, teammate review and branch protection remain pending. |
| P1 technical reproduction | Both pinned source snapshots acquired, decoded and compared. Exact membership, order and labels match. Private processed tables and aggregate development EDA generated for both datasets. |
| P1 formal use review | Open for both complete processed bundles. The owner confirmed private work after the licensing question. The author instructions supply the local P1 reproduction procedure. The available evidence and limits of that scope are in DATA_GOVERNANCE.md. |
| P2–P5 | Pending. No training, model selection, test evaluation, attribution or classroom submission. |

## Environment and commands

Tested on Windows 11 AMD64, CPython 3.14.6, Git 2.48.1.windows.1, 12 logical CPUs. NVIDIA GeForce GTX 1660 SUPER detected. All checks ran on CPU. GitHub CLI was absent. The Python launcher listed no registered installations. The existing Conda distribution supplied the interpreter. A trial venv using system site packages exposed unrelated Conda dependency conflicts. The final venv has `include-system-site-packages = false`. Binary wheels came from local pip cache and official PyPI downloads. No system Python packages were changed. Dependencies for model training are deferred.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --no-index --find-links outputs/wheels -r requirements.txt -r requirements-dev.txt
python -m pip install --no-index --no-build-isolation -e . --no-deps
python -m pip check
ruff check .
python -m pytest -q
python scripts/bootstrap_data.py --dataset all --archive-dir "$env:USERPROFILE\Downloads"
python scripts/bootstrap_data.py --dataset all
python scripts/audit_splits.py --dataset all
python scripts/preprocess_data.py --dataset all
python scripts/run_eda.py --dataset all
```

The offline wheel directory is local and ignored. The README gives the standard fresh-install commands. Dependency checks passed. Ruff initially reported style violations, which were fixed. All 28 synthetic CPU tests passed, including the entire staged pipeline, corrupt cached inputs, unsafe serialization rejection, scale conversions, fold coverage, identity/order drift, aliasing and test-label isolation. Both workflow YAML files were parsed with the host's PyYAML after a check in the isolated venv found it absent. Hosted Actions has not run.

## Measured data results

| Dataset | Drug × target IDs | Observed | Missing | Development folds in order | Fixed test | Development mean / median affinity |
|---|---:|---:|---:|---|---:|---|
| DAVIS | 68 × 442 | 30,056 | 0 | 5,010 / 5,009 / 5,009 / 5,009 / 5,009 | 5,010 | 5.4515 / 5.0000 pKd |
| KIBA | 2,111 × 229 | 118,254 | 365,165 | 19,709 each | 19,709 | 11.7201 / 11.5089 KIBA score |

All ten cross-source file pairs have matching SHA-256 digests. All twelve ordered decoded fold digests match between sources. Within each dataset the five development folds plus fixed test exhaust the observed non-NaN entries exactly once. No rows removed or repartitioned. Both datasets had zero invalid RDKit SMILES. DAVIS had 63 excess sequence IDs and one sequence with nonstandard residues. KIBA had 43 excess canonical ligand IDs. The EDA JSON includes distributions and pairwise ID, canonical structure and sequence overlaps. Published metrics and model reruns are outside this phase.

## Failed attempts and next steps

- Direct Git HTTPS lookup failed during name resolution. Direct API and package-index requests from PowerShell also failed. The browser retrieved both revision ZIPs from the author repositories. Their Git trees, blob IDs, lengths and SHA-256 pins were verified before decoding.
- An initial preprocessing and EDA invocation stopped at the unresolved-use gate. The owner had directed private continuation; the final narrow scope and exact upstream fold-use instructions are now recorded separately from the unresolved bundle licenses. Real local processing and development EDA subsequently ran.
- `git init -b main` succeeded in the requested root. `git add` there failed with permission denied creating `.git/index.lock`. No existing files or history were removed. A temporary checkout did not persist between shell calls, so the review checkout was created under ignored project outputs. It uses the configured author identity. Markdown hard-break whitespace in the owner-supplied specifications was preserved.
- `gh auth status` could not run because gh was missing. The in-app GitHub session showed Sign in. Git Credential Manager failed on an inaccessible state path. The newly connected GitHub app subsequently verified the owner. Its exact repository lookup returned HTTP 404 and its installed-repository search returned no matches. The app supports writing existing repositories and has no repository-creation operation. There is no verified remote URL yet.
- Next: use the authenticated owner’s GitHub creation page, verify availability and create the private remote, push both branches and request teammate review. Resolve the remaining use determination and obtain instructor agreement on validation-only model selection. Then implement the P2 DeepDTA and GraphDTA baselines. Training requires a separate instruction.

## Clean-checkout verification

A local clone attempt failed when the Git transport shell could not create its Windows process resource. A detached worktree of implementation commit `e3c1d9a` succeeded. From a new isolated venv, the pinned install, editable install, pip check, Ruff, all 28 tests, archive bootstrap, semantic audit, preprocessing and development EDA passed. All eight aggregate/provenance JSON files matched the committed reports and all ten private processed files matched the original run byte for byte. The review checkout and verification worktree were clean after the run. No raw or row-level outputs are tracked.
