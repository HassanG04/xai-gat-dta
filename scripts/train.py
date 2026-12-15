"""Train a selected model on one authorized development fold; test is never selected here."""

import argparse
import sys
from pathlib import Path

from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_gat_dta.data.authorization import require_benchmark_authorization
from xai_gat_dta.data.benchmark import load_development_fold
from xai_gat_dta.data.dataset import DTADataset, collate_dta
from xai_gat_dta.features.protein_esm import ESMEmbeddingService
from xai_gat_dta.models import build_dta_model, representation_schema
from xai_gat_dta.training import fit, seed_everything

parser = argparse.ArgumentParser()
parser.add_argument("dataset", choices=["davis", "kiba"])
parser.add_argument("--fold", type=int, required=True, choices=range(5))
parser.add_argument("--model", choices=["graphdta-gat", "gatv2"], required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--config", type=Path, default=Path("configs/ai_defaults.json"))
parser.add_argument("--epochs", type=int)
parser.add_argument("--patience", type=int)
parser.add_argument("--batch-size", type=int)
parser.add_argument("--learning-rate", type=float)
parser.add_argument("--seed", type=int)
args = parser.parse_args()
repo = Path.cwd()
settings = __import__("json").loads(args.config.read_text(encoding="utf-8"))
epochs = args.epochs if args.epochs is not None else settings["epochs"]
patience = args.patience if args.patience is not None else settings["patience"]
batch_size = args.batch_size if args.batch_size is not None else settings["batch_size"]
learning_rate = args.learning_rate if args.learning_rate is not None else settings["learning_rate"]
seed = args.seed if args.seed is not None else settings["seed"]
require_benchmark_authorization(repo, args.dataset)
train, validation, targets = load_development_fold(repo, args.dataset, args.fold)
schema = representation_schema(args.model)
embeddings = None
if schema == "gatv2":
    from xai_gat_dta.features.protein_esm import ESMConfig
    service = ESMEmbeddingService(Path("artifacts/esm_cache"), ESMConfig(**settings["esm"]))
    used = {record.target_id for record in train + validation}
    embeddings = {tid: service.embed(targets[tid]) for tid in used}
train_data = DTADataset(train, embeddings, schema, protein_sequences=targets)
val_data = DTADataset(validation, embeddings, schema, protein_sequences=targets)
loader = lambda ds, shuffle: DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                                         collate_fn=collate_dta, num_workers=0)
seed_everything(seed)
model_config = settings["graphdta_gat"] if schema == "graphdta" else settings["gatv2"]
model = build_dta_model(args.model, model_config)
fit(model, loader(train_data, True), loader(val_data, False), args.output,
    epochs=epochs, patience=patience, learning_rate=learning_rate, seed=seed)
