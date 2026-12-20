"""Reconcile development-only attribution files with the frozen study. Print aggregates only."""

import itertools
import json
import math
from statistics import median

import cv_explanations as xai
import repeated_development as cv
import report_repeated_cv as report
import structural_screen as panel
import structural_validation as structural
from PIL import Image

FIELDS = (
    "ig_delta",
    "shap_delta",
    "top_change",
    "random_change",
    "bottom_change",
    "repeat_mean_abs_difference",
    "protein_coverage",
)
VECTORS = ("atoms", "residues", "shap")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def inspect(folder, arm, sample):
    stats = cv.read(folder / "diagnostics.json")
    require(
        stats["model"] == ("gatv2" if arm == "readout-mean" else arm)
        and stats["sample_index"] == sample,
        "Wrong attribution source",
    )
    require(
        all(math.isfinite(stats[k]) for k in (*FIELDS, "prediction"))
        and 0 < stats["protein_coverage"] <= 1,
        "Invalid diagnostic",
    )
    for filename in ("molecule_ig.png", "protein_ig.png", "shap.png"):
        with Image.open(folder / filename) as im:
            im.verify()
    return stats


def aggregate(rows, pairs):
    require(len(rows) == len(pairs) == 15, "Incomplete model group")
    metrics = {k: median(abs(r[k]) for r in rows) for k in FIELDS}
    metrics["max_ig"] = max(abs(r["ig_delta"]) for r in rows)
    metrics["max_shap"] = max(abs(r["shap_delta"]) for r in rows)
    metrics["partial_protein"] = sum(r["protein_coverage"] < 1 for r in rows)
    for ref in ("random", "bottom"):
        metrics["beats_" + ref] = sum(r["top_change"] > r[ref + "_change"] for r in rows)
    for key, values in (("control", [r["randomized_cosine"] for r in rows]), ("seeds", pairs)):
        for vector in VECTORS:
            valid = [row[vector] for row in values if row[vector] is not None]
            require(all(math.isfinite(x) and abs(x) <= 1.000001 for x in valid), "Invalid cosine")
            metrics[key + "_" + vector] = median(valid) if valid else None
            metrics[key + "_" + vector + "_n"] = len(valid)
    return metrics


def verify_cases(base, sources, cases):
    summary = cv.read(base / "summary.json")
    require(summary["scope"] == "development only", "Wrong scope")
    scores, pairs = [], []
    for d, f, arm in itertools.product(cv.DATASETS, cv.FOLDS, cv.MODELS):
        trained = {}
        for seed in cv.SEEDS:
            key = cv.key(seed, f, d, arm)
            folder = base / key
            for mode in ("trained", "random"):
                info = inspect(folder / mode, arm, cases[d, f])
                if mode == "trained":
                    row = {field: info[field] for field in FIELDS}
            trained[seed] = folder / "trained"
            row.update(
                dataset=d,
                fold=f,
                model=arm,
                seed=seed,
                randomized_cosine=xai.similarities(trained[seed], folder / "random"),
            )
            require(
                cv.read(folder / "receipt.json")
                == dict(
                    row, source_sha256=sources[key], selection="lowest validation sample index"
                ),
                "Mismatched explanation receipt",
            )
            scores.append(row)
        for a, b in itertools.combinations(cv.SEEDS, 2):
            pairs.append(
                {
                    "dataset": d,
                    "fold": f,
                    "model": arm,
                    "seeds": [a, b],
                    "cosine": xai.similarities(trained[a], trained[b]),
                }
            )
    require(scores == summary["scores"] and pairs == summary["across_seeds"], "Summary mismatch")
    return {
        f"{d}/{arm}": aggregate(
            [s for s in scores if (s["dataset"], s["model"]) == (d, arm)],
            [s["cosine"] for s in pairs if (s["dataset"], s["model"]) == (d, arm)],
        )
        for d, arm in itertools.product(cv.DATASETS, cv.MODELS)
    }


def verify_contacts(base, sources):
    for name in panel.PINS:
        panel.reference(name)
    saved = cv.read(base / "overlap.json")
    recomputed, results = [], {}
    for d in cv.DATASETS:
        for pdb, matches in panel.screen(d):
            for f, case in matches:
                folder = base / d / pdb / str(case.sample_index)
                mapped = structural.mapped_contacts(pdb, case)
                require(mapped == cv.read(folder / "mapping.json"), "Changed contact mapping")
                atoms = {a for c in mapped["contacts"] for a in c["atoms"]}
                residues = {c["position"] - 1 for c in mapped["contacts"]}
                rows = []
                for seed, arm in itertools.product(cv.SEEDS, cv.MODELS):
                    path = folder / str(seed) / arm
                    stats = inspect(path, arm, case.sample_index)
                    require(stats.get("smiles_coverage", 1) == 1, "Truncated ligand")
                    vec = xai.vectors(path)
                    rows.append(
                        {
                            "model": arm,
                            "seed": seed,
                            "sha256": sources[cv.key(seed, f, d, arm)],
                            "atoms": structural.overlap(
                                vec["atoms"], atoms, math.ceil(len(vec["atoms"]) / 5)
                            ),
                            "residues": structural.overlap(vec["residues"], residues, 10),
                        }
                    )
                recomputed.append({"dataset": d, "structure": pdb, "fold": f, "results": rows})
                for r in rows:
                    for part in ("atoms", "residues"):
                        counts = results.setdefault(
                            r["model"] + "/" + part,
                            {
                                "hits": 0,
                                "expected": 0,
                                "chosen": 0,
                                "contacts": 0,
                                "visible": 0,
                                "runs": 0,
                                "nonzero": 0,
                            },
                        )
                        v = r[part]
                        counts["hits"] += v["hits"]
                        counts["expected"] += v["random_expectation"]
                        counts["chosen"] += v["k"]
                        counts["contacts"] += v["contacts"]
                        counts["visible"] += v["visible"]
                        counts["runs"] += 1
                        counts["nonzero"] += int(v["hits"] > 0)
    require(saved == recomputed and len(saved) == 2, "Contact result mismatch")
    return results


def main():
    root = cv.ROOT / "artifacts"
    study = root / "cv90-v1"
    report.verified(study)
    sources = {s["key"]: s["sha256"] for s in cv.read(study / "completed.json")}
    cases = {}
    for d, f in itertools.product(cv.DATASETS, cv.FOLDS):
        _, val, _ = cv.load_development_fold(cv.ROOT, d, f)
        cases[d, f] = min(v.sample_index for v in val)
    groups = verify_cases(root / "cv90-explanations-v1", sources, cases)
    contacts = verify_contacts(root / "cv90-contacts-v1", sources)
    print(json.dumps({"groups": groups, "contacts": contacts}, allow_nan=False))


if __name__ == "__main__":
    main()
