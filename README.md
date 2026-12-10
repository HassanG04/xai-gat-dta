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
