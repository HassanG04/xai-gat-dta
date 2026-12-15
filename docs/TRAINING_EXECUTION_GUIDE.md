# Local execution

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

For local notebook explanations place a cases.json array under artifacts/PROTOCOL/DATASET. Each record must give sample_index and evidence (local JSON path). See [the mapping contract](AI_IMPLEMENTATION.md). Do not save executed local notebooks or row-level outputs in Git. Manual evaluation requires a matching refit receipt. All prior experimental artifacts are excluded from these runs.
