"""Evaluate a checkpoint on the fixed test partition; never tune from this command."""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_gat_dta.data.authorization import require_benchmark_authorization
from xai_gat_dta.data.benchmark import load_benchmark_records
from xai_gat_dta.data.dataset import DTADataset, collate_dta
from xai_gat_dta.features.protein_esm import ESMEmbeddingService
from xai_gat_dta.models import GATv2DTA, GraphDTAGAT
from xai_gat_dta.training import predict, regression_metrics
from xai_gat_dta.visualization import save_prediction_scatter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", choices=["davis", "kiba"])
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--model", choices=["graphdta-gat", "gatv2"], required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
repo = Path.cwd()
require_benchmark_authorization(repo, args.dataset)
records, targets = load_benchmark_records(repo, args.dataset, 0, "test")
schema = "graphdta" if args.model == "graphdta-gat" else "gatv2"
embeddings = None
if schema == "gatv2":
    service = ESMEmbeddingService(Path("artifacts/esm_cache"))
    used_targets = {record.target_id for record in records}
    embeddings = {tid: service.embed(targets[tid]) for tid in used_targets}
dataset = DTADataset(records, embeddings, schema, protein_sequences=targets)
loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_dta, num_workers=0)
payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
model = (GraphDTAGAT(**payload.get("model_config", {})) if schema == "graphdta"
         else GATv2DTA(**payload.get("model_config", {})))
model.load_state_dict(payload["model"])
y_true, y_pred, metadata = predict(model, loader)
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["sample_index", "drug_id", "target_id", "affinity", "prediction"])
    writer.writerows([*row, actual, predicted] for row, actual, predicted in zip(metadata, y_true, y_pred))
(args.output.with_suffix(".metrics.json")).write_text(
    json.dumps(regression_metrics(y_true, y_pred), indent=2), encoding="utf-8")
save_prediction_scatter(y_true, y_pred, args.output.with_suffix(".png"))
