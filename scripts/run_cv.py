"""Run the five prescribed dev-fold validation runs and aggregate validation metrics only."""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", choices=["davis", "kiba"])
parser.add_argument("--model", choices=["graphdta-gat", "gatv2", "attentiondta"], required=True)
parser.add_argument("--output-root", type=Path, required=True)
parser.add_argument("--config", type=Path, default=Path("configs/ai_defaults.json"))
args = parser.parse_args()
script = Path(__file__).with_name("train.py")
fold_metrics = []
for fold in range(5):
    output = args.output_root / f"fold_{fold}"
    subprocess.run(
        [
            sys.executable,
            str(script),
            args.dataset,
            "--fold",
            str(fold),
            "--model",
            args.model,
            "--config",
            str(args.config),
            "--output",
            str(output),
        ],
        check=True,
    )
    fold_metrics.append(
        json.loads((output / "validation_metrics.json").read_text(encoding="utf-8"))
    )
keys = fold_metrics[0].keys()
summary = {
    key: {
        "mean": statistics.mean(row[key] for row in fold_metrics),
        "stdev": statistics.stdev(row[key] for row in fold_metrics),
    }
    for key in keys
}
args.output_root.mkdir(parents=True, exist_ok=True)
(args.output_root / "cross_validation.json").write_text(
    json.dumps(
        {
            "validation_folds": fold_metrics,
            "summary": summary,
            "selection_source": "five development-fold validation metrics only",
        },
        indent=2,
    ),
    encoding="utf-8",
)
