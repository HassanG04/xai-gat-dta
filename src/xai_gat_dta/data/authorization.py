"""Central guard for benchmark use; unresolved source rights stop before data reads."""

from __future__ import annotations

import json
from pathlib import Path


def require_benchmark_authorization(repo_root: Path, dataset: str) -> dict:
    config = json.loads((repo_root / "configs/benchmarks.json").read_text(encoding="utf-8"))
    entry = config["datasets"][dataset]
    if entry.get("research_use_status") != "verified" or not entry.get("use_evidence"):
        raise PermissionError(
            f"{dataset} research use remains unresolved; resolve rights evidence before benchmark access"
        )
    return entry
