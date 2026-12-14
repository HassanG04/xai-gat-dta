"""Explicit opt-in model weight download; never invoked by imports or training."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_gat_dta.features.protein_esm import ESMConfig, download_model

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=Path("models/esm2_t12_35M"))
args = parser.parse_args()
config = ESMConfig()
download_model(config.model_id, config.revision, args.output)
print(f"Downloaded {config.model_id}@{config.revision} to {args.output}")
