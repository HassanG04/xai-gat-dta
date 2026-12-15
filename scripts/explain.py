"""Explain one fixed pair from a previously frozen scratch refit."""

import argparse
import json
from pathlib import Path

from xai_gat_dta.data.authorization import require_benchmark_authorization
from xai_gat_dta.data.benchmark import load_benchmark_records
from xai_gat_dta.explain.pair import explain_pair
from xai_gat_dta.training.freeze import frozen_model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", choices=["davis", "kiba"])
parser.add_argument("--model", choices=["gatv2", "graphdta-gat", "attentiondta"], required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--sample-index", type=int, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--evidence", type=Path)
args = parser.parse_args()
require_benchmark_authorization(Path.cwd(), args.dataset)
model = frozen_model(args.checkpoint, args.dataset, args.model)
if not (args.checkpoint.parent.parent/"test.metrics.json").is_file():
    raise ValueError("Complete the frozen evaluation before opening test examples")
records, _ = load_benchmark_records(Path.cwd(), args.dataset, 0, "test")
(record,) = [r for r in records if r.sample_index == args.sample_index]
explain_pair(
    model,
    args.model,
    record,
    args.output_dir,
    evidence=json.loads(args.evidence.read_text()) if args.evidence else None,
)
