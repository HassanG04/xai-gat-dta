"""Evaluate private GPU development snapshots on CPU and export separate exploratory copies."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import torch

from xai_gat_dta.data.authorization import require_benchmark_authorization
from xai_gat_dta.data.benchmark import load_development_fold
from xai_gat_dta.models import build_dta_model
from xai_gat_dta.training.diagnostics import diagnose


def run(repo, dataset, source, output, models=("graphdta-gat", "gatv2")):
    require_benchmark_authorization(repo, dataset)
    manifest = json.loads((source / "manifest.json").read_text())
    audit = json.loads((repo / f"reports/data/{dataset}_audit.json").read_text())
    fold = manifest["validation_fold"]
    if (
        manifest["scope"] != "development only"
        or sorted(manifest["training_folds"]) != [i for i in range(5) if i != fold]
        or manifest["splits"][dataset]["fold_hashes"] != audit["ordered_pair_label_sha256"][:5]
    ):
        raise ValueError("Inconsistent development protocol")
    training, validation, _ = load_development_fold(repo, dataset, fold)
    dest = output / dataset
    dest.mkdir(parents=True, exist_ok=False)
    for name in models:
        # Read one immutable byte sequence even if the original runner saves another epoch.
        data = (source / dataset / name / "best-development.pt").read_bytes()
        ck = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if (
            ck["dataset"] != dataset
            or ck["architecture"] != name
            or ck["fold"] != fold
            or ck["seed"] != manifest["seed_used"]
            or ck["scope"] != "development only"
            or "training_offset" in ck
        ):
            raise ValueError("Wrong model, membership, seed or previously adjusted checkpoint")
        cfg = manifest["config"][name.replace("-", "_")]
        model = build_dta_model(name, cfg)
        model.load_state_dict(ck["model"])
        report = diagnose(model, name, training, validation, ck["validation_mse"])
        metadata = {
            "dataset": dataset,
            "architecture": name,
            "model_config": cfg,
            "epoch": ck["epoch"],
            "fold": fold,
            "seed": ck["seed"],
            "scope": "development only",
            "training_offset": report["training_offset"],
            "source_sha256": hashlib.sha256(data).hexdigest(),
            "fold_hashes": manifest["splits"][dataset]["fold_hashes"],
        }
        path = dest / f"{name}-adjusted.pt"
        torch.save(
            dict(
                metadata,
                model=model.state_dict(),
                validation_mse=report["corrected_validation"]["rmse"] ** 2,
            ),
            path,
        )
        report.update(metadata, adjusted_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (dest / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(dataset, name, report["corrected_validation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["davis", "kiba", "all"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", choices=["graphdta-gat", "gatv2"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    for folder in (args.source, args.output):
        if not folder.resolve().is_relative_to((root / "artifacts").resolve()):
            parser.error("Use private local folders inside artifacts/")
    if args.output.resolve().is_relative_to(
        args.source.resolve()
    ) or args.source.resolve().is_relative_to(args.output.resolve()):
        parser.error("Use separate source and output folders")
    torch.set_num_threads(2)
    for dataset in ("davis", "kiba") if args.dataset == "all" else [args.dataset]:
        models = (args.model,) if args.model else ("graphdta-gat", "gatv2")
        run(root, dataset, args.source, args.output, models)
