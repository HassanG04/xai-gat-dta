"""Execute only the synthetic notebook in a clean kernel. Never persist cell output to Git."""

import os
import sys
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as runtime:
    os.environ["JUPYTER_RUNTIME_DIR"] = runtime
    os.environ["JUPYTER_CONFIG_DIR"] = runtime
    os.environ["IPYTHONDIR"] = runtime
    os.environ["JUPYTER_DATA_DIR"] = runtime
    os.environ["MPLCONFIGDIR"] = runtime
    os.environ["XAI_HOSTED"] = "1"
    os.environ["TMPDIR"] = runtime
    os.environ["TEMP"] = runtime
    os.environ["TMP"] = runtime
    import nbformat
    from jupyter_client import KernelManager
    from nbclient import NotebookClient

    path = Path("notebooks/XAI_GAT_DTA_Regression.ipynb")
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    assert all(not c.get("outputs") for c in notebook.cells)
    km = KernelManager(kernel_name="python3")
    km.kernel_spec.argv[0] = sys.executable
    client = NotebookClient(notebook, km=km, timeout=240, resources={"metadata": {"path": runtime}})
    print("Running", len(notebook.cells), "cells")
    with client.setup_kernel(cleanup_kc=True):
        for i, c in enumerate(notebook.cells):
            client.execute_cell(c, i)
            if c.cell_type == "markdown":
                print(c.source.splitlines()[0], flush=True)
    assert (
        sum("image/png" in o.get("data", {}) for c in notebook.cells for o in c.get("outputs", []))
        >= 9
    )
    print("Synthetic end-to-end notebook passed")
