"""Validate exhaustive Setting 1 partitions and compare each decoded sample in fold order."""

import hashlib
import json

import numpy as np

from .preprocess import Benchmark


def check_partition(dev: list, test: list, n: int) -> list[list[int]]:
    if not isinstance(dev, list) or len(dev) != 5:
        raise ValueError("Expected five development folds")
    folds = [*dev, test]
    seen = set()
    for fold in folds:
        if not isinstance(fold, list) or not fold:
            raise ValueError("Empty or malformed fold")
        for i in fold:
            if type(i) is not int or not 0 <= i < n or i in seen:
                raise ValueError("Invalid or repeated fold ordinal")
            seen.add(i)
    if len(seen) != n:
        raise ValueError("Incomplete fold coverage")
    return folds


def ordered_hashes(b: Benchmark) -> list[str]:
    drugs, targets = list(b.drugs), list(b.targets)
    result = []
    for fold in b.folds:
        digest = hashlib.sha256()
        for i in fold:
            row = [
                i,
                drugs[b.rows[i]],
                targets[b.cols[i]],
                float(b.raw[i]).hex(),
                float(b.labels[i]).hex(),
            ]
            digest.update(
                (json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n").encode()
            )
        result.append(digest.hexdigest())
    return result


def compare(a: Benchmark, b: Benchmark) -> dict:
    hashes = ordered_hashes(a)
    if (
        list(a.drugs.items()) != list(b.drugs.items())
        or list(a.targets.items()) != list(b.targets.items())
        or not np.array_equal(a.matrix, b.matrix, equal_nan=True)
        or a.folds != b.folds
        or hashes != ordered_hashes(b)
    ):
        raise ValueError(
            "Author copies disagree on entities, matrix, fold membership/order or labels"
        )
    return {
        "schema_version": 1,
        "shape": list(a.matrix.shape),
        "observed": len(a.rows),
        "missing": int(np.isnan(a.matrix).sum()),
        "fold_sizes": list(map(len, a.folds)),
        "fold_order": ["dev0", "dev1", "dev2", "dev3", "dev4", "test"],
        "ordered_pair_label_sha256": hashes,
        "exact_cross_source_match": True,
        "disjoint_exhaustive": True,
    }
