"""Aggregate only present final-evaluation metrics; missing experiments remain missing."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

METRIC_KEYS = ("mse", "rmse", "mae", "ci", "pearson", "spearman")


def collect_evaluations(root: Path, datasets: list[str], models: list[str]):
    rows, missing = [], []
    for dataset in datasets:
        for model in models:
            path = root / dataset / model / "test_predictions.metrics.json"
            if not path.is_file():
                missing.append({"dataset": dataset, "model": model, "expected_path": str(path),
                                "reason": "metrics file not found"})
                continue
            try:
                metrics = json.loads(path.read_text(encoding="utf-8"))
                values = {key: metrics[key] for key in METRIC_KEYS}
                if any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(float(value)) for value in values.values()):
                    raise ValueError("metrics must be finite numeric values")
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                missing.append({"dataset": dataset, "model": model, "expected_path": str(path),
                                "reason": f"invalid metrics file: {exc}"})
                continue
            rows.append({"dataset": dataset, "model": model,
                         **{key: float(value) for key, value in values.items()},
                         "metrics_path": str(path)})
    return rows, missing


def write_comparison(root: Path, output_dir: Path, datasets: list[str], models: list[str]) -> dict:
    rows, missing = collect_evaluations(root, datasets, models)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "model_comparison.csv"
    columns = ["dataset", "model", *METRIC_KEYS, "metrics_path"]
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    missing_path = output_dir / "missing_results.json"
    missing_path.write_text(json.dumps({"expected_pairs": len(datasets) * len(models),
                                        "available_pairs": len(rows), "missing": missing}, indent=2),
                            encoding="utf-8")
    _write_chart(rows, datasets, models, output_dir / "model_comparison.png")
    return {"rows": rows, "missing": missing, "csv": csv_path,
            "missing_report": missing_path, "chart": output_dir / "model_comparison.png"}


def _write_chart(rows, datasets, models, path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Install requirements-xai.txt to generate comparison charts") from exc
    fig, axes = plt.subplots(max(1, len(datasets)), 1,
                             figsize=(max(7, len(models) * 1.7), 4 * max(1, len(datasets))),
                             squeeze=False)
    for index, dataset in enumerate(datasets):
        ax = axes[index][0]
        present = {row["model"]: row for row in rows if row["dataset"] == dataset}
        names = [name for name in models if name in present]
        if not names:
            ax.text(.5, .5, "No evaluation metrics available", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_title(dataset.upper())
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        x = np.arange(len(names))
        ax.bar(x - .18, [present[name]["rmse"] for name in names], .36,
               color="#3274a1", label="RMSE")
        ax.set_ylabel("RMSE")
        ax.set_xticks(x, names)
        ax.set_title(dataset.upper())
        ci_ax = ax.twinx()
        ci_ax.bar(x + .18, [present[name]["ci"] for name in names], .36,
                  color="#c43c39", label="CI")
        ci_ax.set_ylabel("Concordance index")
        handles_a, labels_a = ax.get_legend_handles_labels()
        handles_b, labels_b = ci_ax.get_legend_handles_labels()
        ax.legend(handles_a + handles_b, labels_a + labels_b, loc="best")
    fig.suptitle("Final evaluation comparison (available results only)")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
