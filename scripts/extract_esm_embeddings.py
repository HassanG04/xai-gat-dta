"""Extract unique target embeddings from a processed benchmark snapshot after gate approval."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_gat_dta.data.authorization import require_benchmark_authorization
from xai_gat_dta.features.protein_esm import ESMEmbeddingService

parser = argparse.ArgumentParser()
parser.add_argument("dataset", choices=["davis", "kiba"])
parser.add_argument("--repo", type=Path, default=Path.cwd())
parser.add_argument("--cache", type=Path, default=Path("artifacts/esm_cache"))
args = parser.parse_args()
require_benchmark_authorization(args.repo, args.dataset)
targets = args.repo / "data/processed/v1" / args.dataset / "targets.csv"
service = ESMEmbeddingService(args.cache)
with targets.open(encoding="utf-8", newline="") as source:
    for row in csv.DictReader(source):
        service.embed(row["sequence"])
print(f"Cached embeddings for unique target rows in {targets}")
