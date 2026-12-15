"""Aggregate five completed development-fold results without reading benchmark data."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch


def aggregate(cv_root: Path) -> dict:
    rows = []
    for fold in range(5):
        folder = cv_root / f"fold_{fold}"
        metric_path = folder / "validation_metrics.json"
        checkpoint_path = folder / "best.pt"
        if not metric_path.is_file() or not checkpoint_path.is_file():
            raise FileNotFoundError(f"Fold {fold} is incomplete: {folder}")
        metrics = json.loads(metric_path.read_text(encoding="utf-8"))
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint.get("epoch"), int):
            raise TypeError(f"Fold {fold} checkpoint has no integer best epoch")
        rows.append({"fold": fold, "best_epoch": checkpoint["epoch"], **metrics})
    keys = [key for key in rows[0] if key not in {"fold", "best_epoch"}]
    summary = {
        key: {
            "mean": statistics.mean(float(row[key]) for row in rows),
            "stdev": statistics.stdev(float(row[key]) for row in rows),
        }
        for key in keys
    }
    summary["best_epoch"] = {
        "median": statistics.median(row["best_epoch"] for row in rows),
        "mean": statistics.mean(row["best_epoch"] for row in rows),
        "stdev": statistics.stdev(row["best_epoch"] for row in rows),
    }
    return {
        "validation_folds": rows,
        "summary": summary,
        "selection_source": "five development-fold validation metrics only",
        "test_used_for_selection": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv-root", type=Path, required=True)
    args = parser.parse_args()
    output = args.cv_root / "cross_validation.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing CV summary: {output}")
    result = aggregate(args.cv_root)
    args.cv_root.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
