"""Private development examples from a static run. Never select a case by its score."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import torch

from xai_gat_dta.data.benchmark import load_development_fold
from xai_gat_dta.explain.pair import explain_pair
from xai_gat_dta.models import build_dta_model


def explain_dataset(root, source, target, dataset):
    _, validation, _ = load_development_fold(root, dataset, 0)
    case = min(validation, key=lambda row: row.sample_index)
    manifest = json.loads((source / "manifest.json").read_text())
    audit = json.loads((root / f"reports/data/{dataset}_audit.json").read_text())
    if (
        manifest["scope"] != "development only"
        or manifest["validation_fold"] != 0
        or manifest["training_folds"] != [1, 2, 3, 4]
        or manifest["splits"][dataset]["fold_hashes"] != audit["ordered_pair_label_sha256"][:5]
    ):
        raise ValueError("Development manifest mismatch")
    for name in ("graphdta-gat", "gatv2", "attentiondta"):
        raw = (source / dataset / name / "best-development.pt").read_bytes()
        ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if (
            ck["dataset"] != dataset
            or ck["architecture"] != name
            or ck["scope"] != "development only"
            or ck["fold"] != 0
            or ck["seed"] != manifest["seed_used"]
            or "training_offset" in ck
        ):
            raise ValueError("Development checkpoint mismatch")
        model = build_dta_model(name, manifest["config"][name.replace("-", "_")])
        model.load_state_dict(ck["model"])
        folder = target / dataset / name
        torch.manual_seed(42)
        stats = explain_pair(model.eval(), name, case, folder, steps=64, permutations=8, window=32)
        report = {
            "scope": "exploratory development only",
            "selection": "lowest validation fold 0 sample index",
            "epoch": ck["epoch"],
            "seed": ck["seed"],
            "steps": 64,
            "permutations_per_seed": 8,
            "residue_window": 32,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        (folder / "source.json").write_text(json.dumps(report, indent=2))
        print(
            dataset,
            name,
            "IG residual",
            stats["ig_delta"],
            "SHAP residual",
            stats["shap_delta"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    for folder in (args.source, args.output):
        if not folder.resolve().is_relative_to((root / "artifacts").resolve()):
            parser.error("Use private local folders in artifacts")
    args.output.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    for dataset in ("davis", "kiba"):
        explain_dataset(root, args.source, args.output, dataset)
