"""Refit on all development rows using the median best epoch from five CV folds."""

import argparse
import hashlib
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
from xai_gat_dta.models import build_dta_model, representation_schema
from xai_gat_dta.training import fit_fixed_epochs, seed_everything

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", choices=["davis", "kiba"])
parser.add_argument("--model", choices=["graphdta-gat", "gatv2", "attentiondta"], required=True)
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
    selection = json.loads((checkpoint_path.parent / "selection.json").read_text())
    required = {
        "model": args.model,
        "dataset": args.dataset,
        "fold": fold,
        "seed": settings["seed"],
        "settings": settings,
        "epochs": settings["epochs"],
        "patience": settings["patience"],
        "batch_size": settings["batch_size"],
        "learning_rate": settings[
            "attention_learning_rate" if args.model == "attentiondta" else "learning_rate"
        ],
        "protocol": "setting1-scratch-v2",
    }
    if (
        selection.pop("checkpoint_sha256", None)
        != hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Validation checkpoint changed after selection")
    if selection != required:
        raise ValueError("Mismatched fold, seed, protocol or hyperparameters")
    best_epochs.append(
        int(torch.load(checkpoint_path, map_location="cpu", weights_only=True)["epoch"])
    )
epochs = statistics.median(best_epochs)
train, validation, targets = load_development_fold(repo, args.dataset, 0)
records = sorted(train + validation, key=lambda record: record.sample_index)
schema = representation_schema(args.model)
dataset = DTADataset(records, schema)
loader = DataLoader(
    dataset, batch_size=settings["batch_size"], shuffle=True, collate_fn=collate_dta, num_workers=0
)
seed_everything(settings["seed"])
model_config = settings[args.model.replace("-", "_")]
model = build_dta_model(args.model, model_config)
fit_fixed_epochs(
    model,
    loader,
    args.output,
    epochs=int(epochs),
    learning_rate=settings[
        "attention_learning_rate" if args.model == "attentiondta" else "learning_rate"
    ],
    seed=settings["seed"],
)
(args.output / "refit_protocol.json").write_text(
    json.dumps(
        {
            "model": args.model,
            "settings": settings,
            "dataset": args.dataset,
            "seed": settings["seed"],
            "protocol": "setting1-scratch-v2",
            "sha256": hashlib.sha256((args.output / "final.pt").read_bytes()).hexdigest(),
            "training_partitions": "all five development folds",
            "epoch_policy": "median of five validation-selected best epochs",
            "epochs": int(epochs),
            "test_used_for_selection": False,
        },
        indent=2,
    ),
    encoding="utf-8",
)
