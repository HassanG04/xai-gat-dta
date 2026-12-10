# AGENTS.md — Codex operating contract

## Mission

Build a reproducible, research-grade, two-person biomedical AI project predicting drug–target affinity from molecular graphs and protein sequences. Compare DeepDTA and GraphDTA on original DAVIS/KIBA Setting 1 splits; add a lightweight GATv2 + frozen ESM-2 model; explain predictions using atom-level Integrated Gradients and, where feasible, grouped SHAP; validate against experimental protein–ligand evidence.

## Read before any implementation

- `START_HERE.md` — kickoff and scope.
- `01_REPOSITORY_SETUP.md` — Git, GitHub, environment, project tree, CI.
- `02_DATA_AND_BENCHMARKS.md` — provenance, preprocessing, split and baseline contracts.
- `03_MODEL_XAI_AND_EXPERIMENTS.md` — models, evaluation, XAI and scientific claims.
- `04_TEAM_AND_SUBMISSION.md` — two-member work allocation and submission gates.

## Non-negotiable rules

1. **Verified data only.** Use original author repositories and peer-reviewed or recognized official sources; no unattributed Kaggle mirrors. Record source URLs, DOI, upstream commit/release, download timestamp, SHA-256, license/use terms and transformations. Unknown license is a redistribution blocker, not an invitation to assign one.
2. **Two published baselines.** DeepDTA and GraphDTA; cite exact papers and identify variants. Keep reference results distinct from actual reruns. Preserve architectural and training details, documenting necessary changes.
3. **Exact benchmark membership.** Original DeepDTA Setting 1 training/development folds and fixed held-out test samples. Audit GraphDTA's upstream files against DeepDTA. Preserve non-NaN indexing and ordering. Do not silently re-split, remove rows or substitute newer datasets.
4. **No leakage.** No test-based checkpoint selection, tuning, preprocessing statistics, model choice or XAI selection. Select hyperparameters on original development folds only. Report any unavoidable deviations from the publication. Historical test-selected GraphDTA numbers are contextual, not a fair improvement target.
5. **Metrics.** MSE, RMSE and CI on identical target scales and test rows. Reproduce baseline CI implementation and tie handling. Regression is the primary task; AUROC/F1 are not required for it.
6. **XAI is mandatory.** Implement faithful atom-level attribution, quantitative masking and stability checks, and biological validation with verified protein–ligand structures. Do not describe attribution as causal binding evidence or clinical advice.
7. **Integrity.** Never fabricate measurements, citations, downloads, passing tests, GPU results, repository URLs or slides. Distinguish planned, running, blocked and completed work. Record failed runs too. No data deletion or existing repo overwrite without explicit authorization.
8. **Secrets and licensing.** No tokens, passwords, `.env`, private identifiers, unlicensed datasets, caches, checkpoints or large artifacts in Git. Inspect staged files before committing. Preserve third-party notices; do not relicense copied code or data. Use a private remote unless the owner explicitly requests otherwise.
9. **Reproducible code.** Small testable functions, clear typing/docstrings, config-driven experiments, deterministic seed handling, CPU smoke tests, pinned tested dependencies and commands that work from a clean checkout. Avoid absolute local paths and hidden notebook state.
10. **Two-member collaboration.** Use issues, feature branches, peer-reviewed pull requests, and a contribution log. Each member must understand the entire method. No force-pushing shared branches or bypassing failed checks.

## Execution phases and gates

- P0 scaffold: directory structure, environment, Git, CI, docs and smoke tests; remote only if available.
- P1 data: verified downloads, provenance manifest, split audits, cleaned data pipeline, EDA and actual reports. Stop if benchmark identity or license-to-use is unresolved.
- P2 baselines: rerun both architectures using identical development/test membership; record configurations and validation-only selection.
- P3 proposed model: train GATv2 + frozen ESM-2; run ablations and report runtime.
- P4 XAI: attribution, faithfulness, structural validation and coverage reporting.
- P5 final: frozen configuration evaluation, reproducibility audit, presentation and Google Classroom submission package.

Execute only the phases requested in the current task. Do not run expensive training or create unrelated cloud resources in the initial kickoff. At the end of every task, record commands, test outcomes, git status, blockers and next steps in `docs/PROJECT_STATUS.md`. Mark unchecked items honestly.
