"""Read processed split rows only after the repository's benchmark-use gate passes."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from .authorization import require_benchmark_authorization
from .dataset import DTARecord
from .preprocess import load as load_pinned_source


def _entities_and_manifest(repo_root: Path, dataset: str):
    config = json.loads((repo_root / "configs/benchmarks.json").read_text(encoding="utf-8"))
    spec = config["datasets"][dataset]
    root = repo_root / "data/processed/v1" / dataset
    def read_entities(filename, key, value):
        with (root / filename).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        result = {row[key]: row[value] for row in rows}
        if len(result) != len(rows) or any(not k or not v for k, v in result.items()):
            raise ValueError(f"Duplicate or empty entity in {filename}")
        return result
    drugs = read_entities("drugs.csv", "drug_id", "smiles")
    targets = read_entities("targets.csv", "target_id", "sequence")
    if len(drugs) != spec["expected_shape"][0] or len(targets) != spec["expected_shape"][1]:
        raise ValueError("Processed entity cardinality differs from benchmark manifest")
    audit_path = repo_root / f"reports/data/{dataset}_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (not audit.get("exact_cross_source_match") or not audit.get("disjoint_exhaustive")
            or audit.get("observed") != spec["expected_observed"]):
        raise ValueError("Processed data lacks a successful pinned source and split audit")
    source_copies = [load_pinned_source(repo_root, config, dataset, source)
                     for source in ("DeepDTA", "GraphDTA")]
    if any(list(source.drugs.items()) != list(drugs.items())
           or list(source.targets.items()) != list(targets.items()) for source in source_copies):
        raise ValueError("Processed drug/protein entity tables differ from the SHA-verified sources")
    return root, drugs, targets, audit


def _records(path: Path, partition: str, drugs: dict, targets: dict):
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            index, did, tid = int(row["sample_index"]), row["drug_id"], row["target_id"]
            if did not in drugs or tid not in targets:
                raise ValueError(f"Broken entity foreign key in sample {index}")
            raw = float(row["affinity_raw"])
            affinity = float(row["affinity"])
            rows.append((index, int(row["dev_fold"]) if partition == "development" else 5,
                         DTARecord(index, did, tid, drugs[did], targets[tid], affinity), raw, affinity))
    return rows


def _verify_processed(rows, audit, expected_count):
    if len(rows) != expected_count or len({row[0] for row in rows}) != len(rows):
        raise ValueError("Processed split sample count or uniqueness differs from benchmark contract")
    for fold_id in range(6):
        group = [row for row in rows if row[1] == fold_id]
        digest = hashlib.sha256()
        for index, _, record, raw, affinity in group:
            line = [index, record.drug_id, record.target_id, float(raw).hex(), float(affinity).hex()]
            digest.update((json.dumps(line, ensure_ascii=True, separators=(",", ":")) + "\n").encode())
        if digest.hexdigest() != audit["ordered_pair_label_sha256"][fold_id]:
            raise ValueError(f"Processed {('test' if fold_id == 5 else f'dev{fold_id}')} partition hash mismatch")


def _verified_snapshot(root, drugs, targets, audit, expected_count):
    development = _records(root / "development.csv", "development", drugs, targets)
    test = _records(root / "test.csv", "test", drugs, targets)
    all_rows = development + test
    _verify_processed(all_rows, audit, expected_count)
    return development, test


def load_benchmark_records(repo_root: Path, dataset: str, fold: int, partition: str):
    require_benchmark_authorization(repo_root, dataset)
    if partition not in {"development", "test"} or not 0 <= fold <= 4:
        raise ValueError("partition must be development/test and fold must be 0..4")
    root, drugs, targets, audit = _entities_and_manifest(repo_root, dataset)
    expected_count = json.loads((repo_root / "configs/benchmarks.json").read_text(encoding="utf-8"))[
        "datasets"][dataset]["expected_observed"]
    development, test = _verified_snapshot(root, drugs, targets, audit, expected_count)
    partition_rows = development if partition == "development" else test
    records = [r[2] for r in partition_rows if partition == "test" or r[1] == fold]
    if not records:
        raise ValueError("Selected split is empty")
    return records, targets


def load_development_fold(repo_root: Path, dataset: str, validation_fold: int):
    """Return four development folds for training and the held-out fifth for validation."""
    require_benchmark_authorization(repo_root, dataset)
    if not 0 <= validation_fold <= 4:
        raise ValueError("validation_fold must be in 0..4")
    root, drugs, targets, audit = _entities_and_manifest(repo_root, dataset)
    expected = json.loads((repo_root / "configs/benchmarks.json").read_text(encoding="utf-8"))[
        "datasets"][dataset]["expected_observed"]
    partition_rows, _ = _verified_snapshot(root, drugs, targets, audit, expected)
    train = [r[2] for r in partition_rows if r[1] != validation_fold]
    validation = [r[2] for r in partition_rows if r[1] == validation_fold]
    if not train or not validation:
        raise ValueError("Training and validation folds must both be nonempty")
    if {r.sample_index for r in train} & {r.sample_index for r in validation}:
        raise ValueError("Training and validation sample indices overlap")
    return train, validation, targets
