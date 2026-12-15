"""Validate processed benchmark alignment and splits; emit aggregates without row data."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from xai_gat_dta.data.authorization import require_benchmark_authorization
from xai_gat_dta.data.benchmark import _records, data_parent
from xai_gat_dta.data.benchmark import manifest as processed_manifest
from xai_gat_dta.data.collisions import collision_report
from xai_gat_dta.data.download import write_json
from xai_gat_dta.data.preprocess import export, load
from xai_gat_dta.data.splits import compare


def verify_dataset(repo: Path, name: str) -> dict:
    require_benchmark_authorization(repo, name)
    config = json.loads((repo / "configs/benchmarks.json").read_text(encoding="utf-8"))
    spec = config["datasets"][name]
    audit_path = repo / f"reports/data/{name}_audit.json"
    eda_path = repo / f"reports/data/{name}_eda.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    eda = json.loads(eda_path.read_text(encoding="utf-8"))

    manifest_checks = {}
    for source, pin in config["sources"].items():
        manifest_path = repo / f"reports/data/{name}_{source}_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("source") != f"{pin['repo']}"
            or manifest.get("revision") != pin["revision"]
        ):
            raise ValueError(
                f"{name}: {source} manifest source/revision does not match the pinned config"
            )
        if manifest.get("dataset") != name:
            raise ValueError(f"{name}: {source} manifest dataset mismatch")
        for relative, expected in spec["files"].items():
            recorded = manifest.get("files", {}).get(relative, {})
            expected_url = f"https://raw.githubusercontent.com/{pin['repo']}/{pin['revision']}/data/{name}/{relative}"
            if (
                recorded.get("url") != expected_url
                or recorded.get("git_blob") != expected[source.lower() + "_blob"]
            ):
                raise ValueError("Source URL or Git blob mismatch")
            if (
                recorded.get("sha256") != expected["sha256"]
                or recorded.get("bytes") != expected["size"]
            ):
                raise ValueError(f"{name}: {source} manifest digest/size mismatch for {relative}")
        manifest_checks[source] = True

    if (
        audit.get("shape") != spec["expected_shape"]
        or audit.get("observed") != spec["expected_observed"]
        or not audit.get("exact_cross_source_match")
        or not audit.get("disjoint_exhaustive")
        or not all(audit.get("file_sha256_equal", {}).values())
    ):
        raise ValueError(f"{name}: pinned raw-file or Setting 1 split audit failed")

    parent = data_parent(repo)
    deep, graph = [load(parent, config, name, k) for k in ("DeepDTA", "GraphDTA")]
    if any(audit[k] != v for k, v in compare(deep, graph).items()):
        raise ValueError("Audit does not match pinned sources")
    # Reconstruct every output into temporary storage and compare bytes, including coordinates.
    folder = parent / "data/processed/v1" / name
    hashes = processed_manifest(folder)
    export(parent, deep, name)
    drugs, targets = deep.drugs, deep.targets
    dev_rows = _records(folder / "development.csv", "development", drugs, targets)
    folds = [[row[2] for row in dev_rows if row[1] == i] for i in range(5)]
    test_records = [row[2] for row in _records(folder / "test.csv", "test", drugs, targets)]
    dev_folds = []
    train_counts = []
    target_counts = []
    for fold in range(5):
        train = [r for i, part in enumerate(folds) if i != fold for r in part]
        validation = folds[fold]
        train_ids = {record.sample_index for record in train}
        validation_ids = {record.sample_index for record in validation}
        if train_ids & validation_ids:
            raise ValueError(f"{name}: training/validation overlap in fold {fold}")
        if any(not math.isfinite(record.affinity) for record in train + validation):
            raise ValueError(f"{name}: non-finite development label in fold {fold}")
        dev_folds.append((validation_ids, {(r.drug_id, r.target_id) for r in validation}))
        train_counts.append(len(train))
        target_counts.append(len(targets))

    test_targets = targets
    if any(not math.isfinite(record.affinity) for record in test_records):
        raise ValueError(f"{name}: non-finite test label")
    dev_ids = set().union(*(fold[0] for fold in dev_folds))
    test_ids = {record.sample_index for record in test_records}
    dev_pairs = [pair for _, pairs in dev_folds for pair in pairs]
    test_pairs = [(record.drug_id, record.target_id) for record in test_records]
    if dev_ids & test_ids:
        raise ValueError(f"{name}: development/test sample-index overlap")
    if len(dev_pairs) != len(set(dev_pairs)) or len(test_pairs) != len(set(test_pairs)):
        raise ValueError(f"{name}: duplicate drug-target pair within a partition")
    if set(dev_pairs) & set(test_pairs):
        raise ValueError(f"{name}: duplicate drug-target pair across development and test")
    total = len(dev_ids) + len(test_ids)
    if total != spec["expected_observed"]:
        raise ValueError(
            f"{name}: processed rows total {total} differs from expected observed count"
        )
    if len(test_records) != audit["fold_sizes"][5] or sum(
        len(fold[0]) for fold in dev_folds
    ) != sum(audit["fold_sizes"][:5]):
        raise ValueError(f"{name}: processed split row counts differ from source audit")

    quality = eda.get("all_entity_quality", {})
    return {
        "dataset": name,
        "source_revisions": {source: pin["revision"] for source, pin in config["sources"].items()},
        "manifests_match_pinned_sources_and_checksums": manifest_checks,
        "source_sha256_and_cross_source_checks_passed": audit["file_sha256_equal"],
        "entity_counts": {"drugs": spec["expected_shape"][0], "targets": spec["expected_shape"][1]},
        "matrix_shape": audit["shape"],
        "expected_observed_pairs": spec["expected_observed"],
        "missing_matrix_entries_unobserved": audit["missing"],
        "development_fold_sizes": audit["fold_sizes"][:5],
        "fixed_test_rows": len(test_records),
        "development_train_rows_per_validation_fold": train_counts,
        "target_count_per_processed_snapshot": target_counts,
        "test_target_count": len(test_targets),
        "development_test_indices_disjoint": True,
        "drug_target_pairs_unique_and_disjoint": True,
        "split_partition_exhaustive": audit["disjoint_exhaustive"],
        "affinity_labels_finite": True,
        "entity_quality": {
            "invalid_smiles": quality.get("invalid_smiles"),
            "duplicate_structure_excess": quality.get("duplicate_structure_excess"),
            "duplicate_sequence_excess": quality.get("duplicate_sequence_excess"),
            "sequences_with_nonstandard_residues": quality.get(
                "sequences_with_nonstandard_residues"
            ),
        },
        "processed_sha256": hashes,
        "equivalent_inputs": collision_report([*folds, test_records]),
        "training_started": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("davis", "kiba", "all"), default="all")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    config = json.loads((args.repo / "configs/benchmarks.json").read_text(encoding="utf-8"))
    datasets = list(config["datasets"]) if args.dataset == "all" else [args.dataset]
    reports = [verify_dataset(args.repo, name) for name in datasets]
    for report in reports:
        write_json(
            args.repo / f"reports/data/{report['dataset']}_processed_verification.json", report
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
