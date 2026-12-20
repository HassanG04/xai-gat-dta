"""Render aggregate results only after verifying the completed private grid."""

import argparse
import json
from pathlib import Path

import repeated_development as cv


def verified(study):
    m = cv.read(study / "manifest.json")
    s = m["study"]
    if (
        s["scope"] != "development only"
        or s["config"] != cv.gpu.CFG
        or s["seeds"] != list(cv.SEEDS)
        or s["folds"] != list(cv.FOLDS)
        or s["models"] != list(cv.MODELS)
        or cv.read(study / "progress.json")["state"] != "Development CV complete"
    ):
        raise ValueError("Incomplete or incompatible study")
    for d in cv.DATASETS:
        audit = cv.read(cv.ROOT / f"reports/data/{d}_audit.json")
        if s["splits"][d] != {
            "hashes": audit["ordered_pair_label_sha256"][:5],
            "sizes": audit["fold_sizes"][:5],
        }:
            raise ValueError("Membership mismatch")
    rows = [
        cv.verify(study / cv.key(*p), p, s["splits"][p[2]]["sizes"][p[1]], s["config"])
        for p in cv.plan()
    ]
    scores = json.loads(json.dumps(cv.aggregate(rows)))
    if rows != cv.read(study / "completed.json") or scores != cv.read(study / "summary.json"):
        raise ValueError("Stored summary disagrees with verified results")
    return m["git"], scores


def render(revision, summary):
    names = {
        "readout-mean": "Improved GATv2-CNN",
        "graphdta-gat": "GraphDTA-GAT",
        "attentiondta": "AttentionDTA",
    }
    lines = [
        "# Matched development results",
        "",
        f"Training revision `{revision}` used 90 scratch fits. The fixed tests remained sealed.",
        "Scores are unweighted fold means per seed, then mean ± sample standard deviation",
        "over seeds 42, 123 and 2026. Lower RMSE is better within a dataset. DAVIS uses pKd",
        "and KIBA uses KIBA scores. CI denotes concordance index. The fold used to select",
        "each checkpoint also supplies its reported validation score. This can favor optimistic",
        "estimates. The shared Setting 1 protocol differs from the published TCBB protocol.",
        "",
    ]
    for section, title in (
        ("all_folds", "All five development folds"),
        ("exclude_tuning_fold", "Sensitivity analysis excluding design fold 0"),
    ):
        lines.extend(
            [
                f"## {title}",
                "",
                "| Dataset | Model | RMSE | MSE | MAE | CI | R² |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for d in cv.DATASETS:
            for name in cv.MODELS:
                row = summary[section][f"{d}/{name}"]
                values = " | ".join(
                    f"{row[m]['mean']:.4f} ± {row[m]['seed_sd']:.4f}" for m in cv.METRICS
                )
                lines.append(f"| {d.upper()} | {names[name]} | {values} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    if args.study.resolve().parent != (cv.ROOT / "artifacts").resolve():
        parser.error("Use the private study directory")
    report = render(*verified(args.study))
    with (args.study / "development-results.md").open("x", encoding="utf-8") as output:
        output.write(report)
