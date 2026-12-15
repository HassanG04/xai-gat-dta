"""Train a selected model on one authorized development fold; test is never selected here."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_gat_dta.data.authorization import require_benchmark_authorization
from xai_gat_dta.data.benchmark import load_development_fold
from xai_gat_dta.data.dataset import DTADataset, collate_dta
from xai_gat_dta.models import build_dta_model, representation_schema
from xai_gat_dta.models.ablations import development_variant
from xai_gat_dta.training import fit, seed_everything
from xai_gat_dta.training.diagnostics import initialize_training_mean

parser = argparse.ArgumentParser()
parser.add_argument("dataset", choices=["davis", "kiba"])
parser.add_argument("--fold", type=int, required=True, choices=range(5))
parser.add_argument("--model", choices=["graphdta-gat", "gatv2", "attentiondta"], required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--config", type=Path, default=Path("configs/ai_defaults.json"))
parser.add_argument("--epochs", type=int)
parser.add_argument("--patience", type=int)
parser.add_argument("--batch-size", type=int)
parser.add_argument("--learning-rate", type=float)
parser.add_argument("--seed", type=int)
parser.add_argument("--ablation", choices=["single-width", "gcn"])
parser.add_argument(
    "--initialize-training-mean",
    action="store_true",
    help="Exploratory graph runs only. Initialize the output bias from this fold's training labels.",
)
args = parser.parse_args()
if args.ablation and (args.model != "gatv2" or args.initialize_training_mean):
    parser.error("Ablations change only one component of the unmodified GATv2-CNN")
if args.initialize_training_mean and args.model == "attentiondta":
    parser.error("Training-mean initialization is only supported for the two graph models")
repo = Path.cwd()
settings = json.loads(args.config.read_text(encoding="utf-8"))
epochs = args.epochs if args.epochs is not None else settings["epochs"]
patience = args.patience if args.patience is not None else settings["patience"]
batch_size = args.batch_size if args.batch_size is not None else settings["batch_size"]
learning_rate = (
    args.learning_rate
    if args.learning_rate is not None
    else settings["attention_learning_rate" if args.model == "attentiondta" else "learning_rate"]
)
seed = args.seed if args.seed is not None else settings["seed"]
require_benchmark_authorization(repo, args.dataset)
train, validation, targets = load_development_fold(repo, args.dataset, args.fold)
schema = representation_schema(args.model)
train_data = DTADataset(train, schema)
val_data = DTADataset(validation, schema)


def loader(ds, shuffle):
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_dta, num_workers=0
    )


seed_everything(seed)
model_config = settings[args.model.replace("-", "_")]
model = (
    development_variant(args.ablation, model_config)
    if args.ablation
    else build_dta_model(args.model, model_config)
)
extra = {}
protocol = "setting1-scratch-v2"
if args.initialize_training_mean:
    protocol = "development-mean-init"
    extra = {"initial_output_bias": initialize_training_mean(model, train)}
elif args.ablation:
    protocol = "development-ablation"
    extra = {"ablation": args.ablation, "parameters": sum(p.numel() for p in model.parameters())}
fit(
    model,
    loader(train_data, True),
    loader(val_data, False),
    args.output,
    epochs=epochs,
    patience=patience,
    learning_rate=learning_rate,
    seed=seed,
)

(args.output / "selection.json").write_text(
    json.dumps(
        {
            "model": args.model,
            "dataset": args.dataset,
            "fold": args.fold,
            "checkpoint_sha256": hashlib.sha256((args.output / "best.pt").read_bytes()).hexdigest(),
            "seed": seed,
            "settings": settings,
            "epochs": epochs,
            "patience": patience,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "protocol": protocol,
            **extra,
        }
    ),
    encoding="utf-8",
)
