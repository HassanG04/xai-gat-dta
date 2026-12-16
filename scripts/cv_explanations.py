"""CPU-only explanations from completed development fits, with seed and randomization checks."""

import argparse
import hashlib
import io
import itertools
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import repeated_development as cv
import torch

from xai_gat_dta.data.benchmark import load_development_fold
from xai_gat_dta.explain.pair import explain_pair
from xai_gat_dta.models import build_dta_model


def cosine(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Incompatible attribution vectors")
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / scale) if scale else None


def vectors(path):
    with np.load(path / "ig.npz", allow_pickle=False) as data:
        result = {k: data[k] for k in ("atoms", "residues")}
    groups = cv.read(path / "diagnostics.json")["groups"]
    result["shap"] = np.asarray([groups[k] for k in sorted(groups)])
    return result


def similarities(left, right):
    if set(cv.read(left / "diagnostics.json")["groups"]) != set(
        cv.read(right / "diagnostics.json")["groups"]
    ):
        raise ValueError("Group identities differ")
    x, y = vectors(left), vectors(right)
    return {k: cosine(x[k], y[k]) for k in x}


def source(study, params, n, pilot):
    seed, fold, d, arm = params
    if pilot:
        folder = (
            cv.ROOT
            / "artifacts"
            / ("gatv2-study/full-f0-s42" if arm == "readout-mean" else "gpu-dev/recovered")
        )
        m = cv.read(folder / "manifest.json")
        hash_list = cv.read(cv.ROOT / f"reports/data/{d}_audit.json")["ordered_pair_label_sha256"][
            :5
        ]
        if (
            m["scope"] != "development only"
            or m["validation_fold"] != fold
            or m["seed_used"] != seed
            or m["splits"][d]["fold_hashes"] != hash_list
            or m["splits"][d]["validation"] != n
        ):
            raise ValueError("Single-fold provenance mismatch")
        r = next(
            r
            for r in cv.read(folder / "progress.json")["runs"]
            if r["dataset"] == d and r["model"] == arm
        )
        if r["state"] not in ("Completed", "Early stop"):
            raise ValueError("Unfinished source")
        folder = folder / d / arm
        best = min(cv.read(folder / "history.json"), key=lambda h: h["validation_mse"])
        digest = r["best_checkpoint_sha256"]
        epoch = best["epoch"]
    else:
        folder = study / cv.key(*params)
        manifest = cv.read(study / "manifest.json")["study"]
        if (
            manifest["scope"] != "development only"
            or manifest["splits"][d]["hashes"]
            != cv.read(cv.ROOT / f"reports/data/{d}_audit.json")["ordered_pair_label_sha256"][:5]
        ):
            raise ValueError("Invalid CV source")
        receipt = cv.verify(folder, params, n, manifest["config"])
        epoch, digest = receipt["epoch"], receipt["sha256"]
    raw = (folder / "best-development.pt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Checkpoint changed")
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    name = "gatv2" if arm == "readout-mean" else arm
    if (
        ck["dataset"] != d
        or ck["fold"] != fold
        or ck["seed"] != seed
        or ck["scope"] != "development only"
        or ck["epoch"] != epoch
        or ck["architecture"] != name
        or "training_offset" in ck
        or (name == "gatv2" and ck.get("variant") != "readout-mean")
    ):
        raise ValueError("Wrong explanation source")
    cfg = ck.get("model_config", cv.gpu.CFG[name.replace("-", "_")])
    model = build_dta_model(name, cfg)
    model.load_state_dict(ck["model"])
    return model.eval(), name, cfg, digest


def explain(study, output, pilot):
    seeds, folds = ((42,), (0,)) if pilot else (cv.SEEDS, cv.FOLDS)
    scores, stability = [], []
    for d, fold in itertools.product(cv.DATASETS, folds):
        _, val, _ = load_development_fold(cv.ROOT, d, fold)
        case = min(val, key=lambda r: r.sample_index)
        for arm in cv.MODELS:
            paths = {}
            for seed in seeds:
                params = (seed, fold, d, arm)
                model, name, cfg, digest = source(study, params, len(val), pilot)
                dest = output / cv.key(*params)
                paths[seed] = dest / "trained"
                for mode in ("trained", "random"):
                    torch.manual_seed(2026 + seed)
                    net = model if mode == "trained" else build_dta_model(name, cfg).eval()
                    stats = explain_pair(
                        net, name, case, dest / mode, steps=128, permutations=16, window=32
                    )
                    if mode == "trained":
                        row = {
                            k: stats[k]
                            for k in (
                                "ig_delta",
                                "shap_delta",
                                "top_change",
                                "random_change",
                                "bottom_change",
                                "repeat_mean_abs_difference",
                                "protein_coverage",
                            )
                        }
                row.update(
                    dataset=d,
                    fold=fold,
                    model=arm,
                    seed=seed,
                    randomized_cosine=similarities(dest / "trained", dest / "random"),
                )
                cv.gpu.write(
                    dest / "receipt.json",
                    {**row, "source_sha256": digest, "selection": "lowest validation sample index"},
                )
                scores.append(row)
                print(cv.key(*params), row["ig_delta"], row["shap_delta"], flush=True)
            for a, b in itertools.combinations(seeds, 2):
                stability.append(
                    {
                        "dataset": d,
                        "fold": fold,
                        "model": arm,
                        "seeds": [a, b],
                        "cosine": similarities(paths[a], paths[b]),
                    }
                )
    cv.gpu.write(
        output / "summary.json",
        {"scope": "development only", "scores": scores, "across_seeds": stability},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Completed seed 42, fold 0 runs only")
    parser.add_argument("--study", type=Path, default=Path("artifacts/cv90-v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for folder in (args.output, args.study):
        if folder.resolve().parent != (cv.ROOT / "artifacts").resolve():
            parser.error("Use separate private artifact directories")
    if not args.pilot and not (args.study / "summary.json").is_file():
        parser.error("Wait for a verified complete study")
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=False)
    explain(args.study, args.output, args.pilot)
