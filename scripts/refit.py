"""Refit on all development rows using the median best epoch from five CV folds."""

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_gat_dta.data.authorization import require_benchmark_authorization
from xai_gat_dta.data.benchmark import load_development_fold
from xai_gat_dta.data.dataset import DTADataset, collate_dta
from xai_gat_dta.features.protein_esm import ESMConfig, ESMEmbeddingService
from xai_gat_dta.models import build_dta_model, representation_schema
from xai_gat_dta.training import fit_fixed_epochs, seed_everything

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", choices=["davis", "kiba"])
parser.add_argument("--model", choices=["graphdta-gat", "gatv2"], required=True)
parser.add_argument("--cv-root", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--config", type=Path, default=Path("configs/ai_defaults.json"))
args = parser.parse_args()
repo = Path.cwd()
require_benchmark_authorization(repo, args.dataset)
settings = json.loads(args.config.read_text(encoding="utf-8"))
cv = json.loads((args.cv_root / "cross_validation.json").read_text(encoding="utf-8"))
if len(cv.get("validation_folds", [])) != 5:
    raise ValueError("Final refit requires exactly five completed development-fold validations")
best_epochs = []
for fold in range(5):
    checkpoint_path = args.cv_root / f"fold_{fold}" / "best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing validation-selected checkpoint: {checkpoint_path}")
    best_epochs.append(int(torch.load(checkpoint_path, map_location="cpu", weights_only=False)["epoch"]))
epochs = statistics.median(best_epochs)
train, validation, targets = load_development_fold(repo, args.dataset, 0)
records = sorted(train + validation, key=lambda record: record.sample_index)
schema = representation_schema(args.model)
embeddings = None
if schema == "gatv2":
    service = ESMEmbeddingService(Path("artifacts/esm_cache"), ESMConfig(**settings["esm"]))
    used_targets = {record.target_id for record in records}
    embeddings = {tid: service.embed(targets[tid]) for tid in used_targets}
dataset = DTADataset(records, embeddings, schema, protein_sequences=targets)
loader = DataLoader(dataset, batch_size=settings["batch_size"], shuffle=True,
                    collate_fn=collate_dta, num_workers=0)
seed_everything(settings["seed"])
model_config = settings["graphdta_gat"] if schema == "graphdta" else settings["gatv2"]
model = build_dta_model(args.model, model_config)
fit_fixed_epochs(model, loader, args.output, epochs=int(epochs),
                 learning_rate=settings["learning_rate"], seed=settings["seed"])
(args.output / "refit_protocol.json").write_text(json.dumps({
    "training_partitions": "all five development folds",
    "epoch_policy": "median of five validation-selected best epochs",
    "epochs": int(epochs), "test_used_for_selection": False
}, indent=2), encoding="utf-8")
