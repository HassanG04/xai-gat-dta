# 01 — Local project and GitHub setup

> Original project specification. See [current status](../PROJECT_STATUS.md) and the [tested setup](../TRAINING_EXECUTION_GUIDE.md) for the delivered workflow.

## Scope and defaults

Scaffold a portable Python project in the user-selected directory; prefer Python 3.11 if compatible with the chosen PyTorch/PyG/RDKit stack. Use a `.venv`; do not change system Python. Default to a private repository `xai-gat-dta` on the authenticated account. Use `main` as the primary branch for a new project. Preserve existing files and Git history; if `origin` exists, inspect it rather than replacing it.

## Target repository layout

```text
xai-gat-dta/
  01_REPOSITORY_SETUP.md
  02_DATA_AND_BENCHMARKS.md
  03_MODEL_XAI_AND_EXPERIMENTS.md
  04_TEAM_AND_SUBMISSION.md
  README.md
  requirements.txt                # tested direct + resolved dependency pins
  requirements-dev.txt
  pyproject.toml
  .gitignore
  .env.example                    # no secrets
  CITATION.cff                    # real authors once provided; do not invent
  THIRD_PARTY_NOTICES.md
  configs/
    davis.yaml
    kiba.yaml
    smoke.yaml
  data/
    README.md
    raw/                         # ignored
    processed/                   # ignored; regeneratable
    cache/                       # ignored
  src/xai_gat_dta/
    __init__.py
    data/{download,preprocess,splits,eda}.py
    features/{molecular,protein}.py
    models/{attentiondta,graphdta,gatv2_dta}.py
    training/{train,evaluate,metrics}.py
    xai/{attribution,faithfulness,structural_validation}.py
    utils/{reproducibility,manifest}.py
  scripts/
    bootstrap_data.py
    audit_splits.py
    run_eda.py
    run_baseline.py
    train_proposed.py
    evaluate.py
    run_xai.py
    validate_biology.py
  notebooks/
    01_eda.ipynb
    02_results_and_xai.ipynb
  tests/
    test_data.py
    test_splits.py
    test_metrics.py
    test_models.py
    test_xai.py
  docs/
    PROJECT_STATUS.md
    DATA_GOVERNANCE.md
    EXPERIMENT_PROTOCOL.md
    CONTRIBUTIONS.md
    REFERENCES.md
  reports/
    data/                        # small audit summaries, no raw records
    figures/                     # small shareable research figures
    results/                     # aggregated metrics only unless approved
  outputs/                       # ignored checkpoints, predictions, logs
  presentation/
    README.md
  .github/
    workflows/ci.yml
    pull_request_template.md
```

The layout is a target, not a claim every module is implemented. During P0/P1, create functional data modules/tests and only minimal package directories for future work. Do not create silent no-op training or attribution scripts; deferred commands must fail clearly or be explicitly absent and documented. Expand the tree phase by phase. Avoid empty tracked directories unless useful placeholders.

## Environment setup

Check `python --version`, `git --version`, `gh --version`, OS and available CPU/GPU. Use actual compatible tested versions of PyTorch, PyTorch Geometric, RDKit, NumPy, pandas, scikit-learn, SciPy, PyYAML, matplotlib, Captum, permutation SHAP, requests, tqdm, Jupyter. Pick compatible binary wheels for the OS and CUDA version; document official PyTorch install instructions if needed. Do not blindly install an untested version matrix. PLIP can be a separate documented environment if its dependencies conflict. Do not rely on an obsolete TensorFlow 1.x stack for the main environment; reimplement baselines faithfully in modern PyTorch, preserving original architecture and documenting differences, or use isolated upstream environments if licensing and runtime permit.

Example commands (run only after dependency pins have been selected and written):

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install -e . --no-deps
python -m pytest -q
```

Record interpreter, OS, package versions, device and install commands in docs. Provide CPU-first smoke tests; a CUDA setup is optional. Ensure requirements.txt is usable by the instructor. Record platform-specific differences rather than claiming identical GPU wheels across platforms.

## Git and GitHub procedure

1. Inspect `git status`, existing remotes, and root directory. If no Git repository exists, run `git init -b main`. If existing history exists, respect it.
2. Create `.gitignore` before staging. Ignore `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/`, `.env`, `data/raw/`, `data/processed/`, `data/cache/`, `outputs/`, model weights (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`), large archives and machine-specific configuration. Avoid global ignore patterns that inadvertently hide required final slides or notebooks. Check reports for prohibited raw data and confidential content.
3. Configure Git author only with the user's actual configured identity; if missing, ask user to supply it or report the blocker. No fake email addresses.
4. Review `git diff --cached` and `git status --short`, then commit only verified work. Suggested initial message: `chore: initialize reproducible DTA research project`.
5. Run `gh auth status`; if signed out, ask user to authenticate interactively (`gh auth login`) without pasting tokens into chat or files. Confirm authenticated owner with `gh api user --jq .login`.
6. If `origin` is absent, check for the desired repository under that owner with `gh repo view OWNER/xai-gat-dta`. Distinguish absence from auth/network errors. If it exists, inspect and ask before connecting to a nonempty or conflicting remote. Do not auto-delete or overwrite it.
7. With a new repository name, valid auth and a verified initial commit, create the remote:

```bash
gh repo create xai-gat-dta --private --source=. --remote=origin --push
git remote -v
gh repo view --json url,visibility,defaultBranchRef
git status --short
```

If remote creation fails, do not claim success; provide the real error without leaking credentials. If the remote is already correct, push normally without force. No public publication or invitations until owner confirms collaborator handles. Use GitHub web UI or appropriate authenticated GitHub tooling to invite Member B with write access when their actual username is supplied.

## CI and branch workflow

- CI on pushes and pull requests: CPU setup, dependency install, lint (`ruff check`), unit tests (`pytest`), import/synthetic-data smoke test. No external dataset, token, GPU or paid resource required for ordinary CI.
- Separately expose opt-in manual dataset audits; never download unverified pickle files in routine untrusted CI.
- Main should remain runnable. Branch examples: `feat/data-pipeline`, `feat/baselines`, `feat/gatv2-cnn`, `feat/xai`, `docs/submission`.
- Require one teammate review for changes when repository permissions permit; if private-plan branch protection is unavailable, document a manual review policy.
- Avoid committing generated binary models and raw data. Keep dataset manifests and reproducibility commands instead.

## Acceptance checks (P0)

- Local repo initialized, README and contributor instructions clear; tests actually run.
- `requirements.txt` and dev requirements tested; no fake package pins.
- `git status` reviewed, first commit recorded if Git identity is available.
- Remote URL and visibility verified, or explicit blocker recorded.
- CI config valid; distinguish locally passing tests from actual GitHub Actions status.

Reference: GitHub CLI official `gh repo create` documentation: https://cli.github.com/manual/gh_repo_create
