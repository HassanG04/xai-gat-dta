"""Private, matched GATv2 development trials. Never reuse a live training directory."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xai_gat_dta.data.benchmark import load_development_fold
from xai_gat_dta.data.dataset import DTADataset, collate_dta
from xai_gat_dta.models import GATv2DTA
from xai_gat_dta.training import fit, seed_everything
from xai_gat_dta.training.diagnostics import initialize_training_mean

ARMS = {
    "original": (False, False),
    "readout": (True, False),
    "mean": (False, True),
    "readout-mean": (True, True),
}


def make_arm(name, config, training, seed):
    readout, center = ARMS[name]
    seed_everything(seed)
    model = GATv2DTA(**config, readout_dropout_only=readout)
    bias = initialize_training_mean(model, training) if center else None
    return model, bias


def run(dataset, args, dest):
    cfg = json.loads((ROOT / "configs/ai_defaults.json").read_text())
    train, validation, _ = load_development_fold(ROOT, dataset, args.fold)
    audit = json.loads((ROOT / f"reports/data/{dataset}_audit.json").read_text())
    if args.pilot:
        rng = np.random.default_rng(args.seed)
        train = [train[i] for i in rng.choice(len(train), 512, replace=False)]
        validation = [validation[i] for i in rng.choice(len(validation), 128, replace=False)]
    train_ds = DTADataset(train, "gatv2")
    val_ds = DTADataset(validation, "gatv2")
    baseline = np.mean([r.affinity for r in train])
    receipt = {
        "protocol": "development-dropout-pilot" if args.pilot else "development-dropout",
        "dataset": dataset,
        "fold": args.fold,
        "fold_hashes": audit["ordered_pair_label_sha256"][:5],
        "seed": args.seed,
        "config": cfg,
        "epochs": 1 if args.pilot else cfg["epochs"],
        "training_rows": len(train),
        "validation_rows": len(validation),
        "training_mean_rmse": float(
            np.sqrt(np.mean([(r.affinity - baseline) ** 2 for r in validation]))
        ),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), ROOT / "src/xai_gat_dta/models/gatv2_dta.py")
        },
        "torch": str(torch.__version__),
        "arms": {},
    }
    dest.mkdir()
    for arm in ARMS:
        model, bias = make_arm(arm, cfg["gatv2"], train, args.seed)
        # Dropout consumes different amounts of RNG in each arm. Keep the sampler independent.
        loaders = [
            DataLoader(
                data,
                batch_size=cfg["batch_size"],
                shuffle=shuffle,
                generator=torch.Generator().manual_seed(args.seed),
                collate_fn=collate_dta,
            )
            for data, shuffle in ((train_ds, True), (val_ds, False))
        ]
        history = fit(
            model,
            *loaders,
            dest / arm,
            epochs=receipt["epochs"],
            patience=cfg["patience"],
            learning_rate=cfg["learning_rate"],
            seed=args.seed,
            device=args.device,
        )
        best = min(history, key=lambda row: row["validation_mse"])
        receipt["arms"][arm] = {
            "initial_mean_bias": bias,
            "model_config": model.configuration,
            "epoch": best["epoch"],
            "validation_rmse": best["validation_rmse"],
            "validation_mae": best["validation_mae"],
            "checkpoint_sha256": hashlib.sha256((dest / arm / "best.pt").read_bytes()).hexdigest(),
        }
        (dest / "comparison.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
        print(dataset, arm, best["validation_rmse"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["davis", "kiba", "all"])
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--seed", type=int, choices=[42, 123, 2026], default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--pilot", action="store_true", help="One epoch on 512/128 sampled rows")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = (ROOT / "artifacts/gatv2-study").resolve()
    if (
        not root.is_relative_to((ROOT / "artifacts").resolve())
        or args.output.resolve().parent != root
    ):
        parser.error("Choose a fresh folder directly inside artifacts/gatv2-study/")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    for dataset in ("davis", "kiba") if args.dataset == "all" else [args.dataset]:
        run(dataset, args, args.output / dataset)
