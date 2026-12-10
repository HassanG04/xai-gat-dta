# XAI-GAT-DTA

Two-person academic project on predicting drug–target affinity. The primary comparison will use DeepDTA, GraphDTA and a GATv2 drug encoder with frozen ESM-2 protein embeddings on the original DAVIS and KIBA Setting 1 splits.

## CPU setup

From the repository root, use CPython 3.14 and activate a project virtual environment. This version was available for the data phase. Recheck compatibility with the model stack before P2.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install -e . --no-deps --no-build-isolation
python -m pip check
python -m ruff check .
python -m pytest -q
```

On Linux or macOS activate with `source .venv/bin/activate`. Ordinary CI uses synthetic fixtures on CPU. The original specification files at the repository root define the phases, team workflow and submission gates.

## Reproduce the private P1 audit

Both processed bundles have an open research-use review. The commands below stop before data access until the applicable use terms have been verified and recorded. The CPU tests exercise the same pipeline with synthetic data. See [data governance](docs/DATA_GOVERNANCE.md).

```bash
python scripts/bootstrap_data.py --dataset all
python scripts/audit_splits.py --dataset all
python scripts/preprocess_data.py --dataset all
python scripts/run_eda.py --dataset all
```

For offline use, download both official GitHub ZIPs for the exact revisions in `configs/benchmarks.json`. Keep the original `DeepDTA-<revision>.zip` and `GraphDTA-<revision>.zip` names and pass their directory to bootstrap with `--archive-dir PATH`. Each CLI also accepts `--dataset davis` or `--dataset kiba`. Existing raw and processed snapshots are rechecked on retry. A mismatch stops the run for inspection.

See the [data dictionary](data/README.md), [audit summaries and EDA](reports/data/), [experiment protocol](docs/EXPERIMENT_PROTOCOL.md), [team workflow](docs/CONTRIBUTIONS.md) and [verification status](docs/PROJECT_STATUS.md). Implementation currently covers P0/P1. Training and final test evaluation are deferred.
