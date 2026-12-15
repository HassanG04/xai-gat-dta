"""Paired TCBB outer-fold comparison. Only available after a reviewed private mapping."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from xai_gat_dta.data.authorization import require_benchmark_authorization
from xai_gat_dta.data.benchmark import load_benchmark_records
from xai_gat_dta.data.dataset import DTADataset, collate_dta
from xai_gat_dta.models import build_dta_model, representation_schema
from xai_gat_dta.training import fit, predict, regression_metrics, seed_everything
from xai_gat_dta.training.protocols import SEEDS, verified_tcbb

NAMES = ("attentiondta", "gatv2")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(repo, dataset, root, proof, splits):
    """Reorder only the approved local records. Store each outer fold separately."""
    by_index = {}
    for i in range(6):
        records, _ = load_benchmark_records(
            repo, dataset, i % 5, "test" if i == 5 else "development"
        )
        by_index.update((r.sample_index, r) for r in records)
    if set(by_index) != set(proof["order"]):
        raise ValueError("TCBB mapped membership differs")
    root.mkdir(parents=True, exist_ok=False)
    for i, parts in enumerate(splits):
        for partition, indices in zip(("train", "valid", "test"), parts):
            path = root / f"{i}-{partition}.json"
            path.write_text(json.dumps([by_index[j].__dict__ for j in indices], sort_keys=True))
    (root / "manifest.json").write_text(
        json.dumps({p.name: digest(p) for p in root.glob("*-*.json")})
    )


def run(repo, dataset, stage):
    spec = require_benchmark_authorization(repo, dataset)
    pin = spec.get("tcbb_review", {})
    if not pin.get("local_nested_cv_authorized") or not pin.get("mapping_sha256"):
        raise PermissionError("No reviewed TCBB order and nested CV permission for this dataset")
    folder = repo / "artifacts/tcbb" / dataset
    mapping = folder / "mapping.json"
    if digest(mapping) != pin["mapping_sha256"]:
        raise ValueError("TCBB mapping does not match approval")
    proof = json.loads(mapping.read_text())
    splits = verified_tcbb(proof["order"], proof, spec["expected_observed"])
    root = folder / pin["mapping_sha256"]
    if stage == "prepare":
        prepare(repo, dataset, root, proof, splits)
        return
    manifest = json.loads((root / "manifest.json").read_text())
    settings = json.loads((repo / "configs/experiment_full.json").read_text())
    from xai_gat_dta.data.records import DTARecord

    def loader(i, part, name):
        path = root / f"{i}-{part}.json"
        if digest(path) != manifest[path.name]:
            raise ValueError("Changed fold")
        rows = [DTARecord(**d) for d in json.loads(path.read_text())]
        if [r.sample_index for r in rows] != splits[i][("train", "valid", "test").index(part)]:
            raise ValueError("Wrong fold membership")
        ds = DTADataset(rows, representation_schema(name))
        return DataLoader(
            ds, batch_size=settings["batch_size"], shuffle=part == "train", collate_fn=collate_dta
        )

    runs = [
        (i, name, seed, root / str(i) / name / str(seed))
        for i in range(5)
        for name in NAMES
        for seed in SEEDS
    ]
    seal = root / "frozen.json"
    if stage in ("test", "explain"):
        expected = json.loads(seal.read_text())
        if expected != {str(d.relative_to(root)): digest(d / "best.pt") for _, _, _, d in runs}:
            raise ValueError("Incomplete or modified frozen run set")
    for i, name, seed, d in runs:
        seed_everything(seed)
        model = build_dta_model(name, settings[name])
        if stage == "fit":
            fit(
                model,
                loader(i, "train", name),
                loader(i, "valid", name),
                d,
                epochs=settings["epochs"],
                patience=settings["patience"],
                seed=seed,
                learning_rate=settings[
                    "attention_learning_rate" if name == "attentiondta" else "learning_rate"
                ],
            )
        else:
            result = d / "test.metrics.json"
            if stage == "test" and result.exists():
                raise FileExistsError(result)
            state = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            if stage == "explain":
                from xai_gat_dta.explain.pair import explain_pair

                if not result.exists():
                    raise ValueError("Complete the frozen evaluations first")
                cases = json.loads((folder / "cases.json").read_text())
                selected = [c for c in cases if c["sample_index"] in splits[i][2]]
                if selected:
                    rows = loader(i, "test", name).dataset.records
                    for case in selected:
                        (record,) = [r for r in rows if r.sample_index == case["sample_index"]]
                        explain_pair(
                            model,
                            name,
                            record,
                            d / "xai" / str(record.sample_index),
                            evidence=json.loads(Path(case["evidence"]).read_text()),
                        )
                continue
            y, p, _ = predict(model, loader(i, "test", name))
            result.write_text(json.dumps(regression_metrics(y, p)))
    if stage == "fit":
        seal.write_text(
            json.dumps({str(d.relative_to(root)): digest(d / "best.pt") for _, _, _, d in runs})
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["davis", "kiba"])
    parser.add_argument("stage", choices=["prepare", "fit", "test", "explain"])
    run(Path.cwd(), **vars(parser.parse_args()))
