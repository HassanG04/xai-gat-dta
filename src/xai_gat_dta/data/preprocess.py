"""Decode verified numeric data without executing pickle instructions."""

from __future__ import annotations

import csv
import hashlib
import json
import pickletools
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .download import source_path, verify


def legacy_matrix(body: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Parse the verified Python 2 ndarray wire layout as data, never as Python calls."""
    ops = [(op.name, arg) for op, arg, _ in pickletools.genops(body) if op.name != "BINPUT"]
    # Both pinned sources use exactly this little-endian, contiguous float64 layout.
    prefix = [
        ("PROTO", 2),
        ("GLOBAL", "numpy.core.multiarray _reconstruct"),
        ("GLOBAL", "numpy ndarray"),
        ("BININT1", 0),
        ("TUPLE1", None),
        ("SHORT_BINSTRING", "b"),
        ("TUPLE3", None),
        ("REDUCE", None),
        ("MARK", None),
        ("BININT1", 1),
        ("LONG1", shape[0]),
        ("LONG1", shape[1]),
        ("TUPLE2", None),
        ("GLOBAL", "numpy dtype"),
        ("SHORT_BINSTRING", "f8"),
        ("BININT1", 0),
        ("BININT1", 1),
        ("TUPLE3", None),
        ("REDUCE", None),
        ("MARK", None),
        ("BININT1", 3),
        ("SHORT_BINSTRING", "<"),
        ("NONE", None),
        ("NONE", None),
        ("NONE", None),
        ("BININT", -1),
        ("BININT", -1),
        ("BININT1", 0),
        ("TUPLE", None),
        ("BUILD", None),
        ("NEWFALSE", None),
    ]
    if (
        ops[: len(prefix)] != prefix
        or len(ops) != len(prefix) + 4
        or ops[-4][0] != "BINSTRING"
        or ops[-3:] != [("TUPLE", None), ("BUILD", None), ("STOP", None)]
    ):
        raise ValueError("Unexpected legacy ndarray layout")
    data = ops[-4][1].encode("latin1")
    if len(data) != 8 * shape[0] * shape[1]:
        raise ValueError("Wrong matrix byte length")
    return np.frombuffer(data, dtype="<f8").reshape(shape)


def ordered_entities(pairs: list[tuple[str, str]]) -> dict[str, str]:
    result = dict(pairs)
    if len(result) != len(pairs) or not all(k and isinstance(v, str) and v for k, v in pairs):
        raise ValueError("Duplicate or empty entity, or invalid entity value")
    return result


@dataclass
class Benchmark:
    drugs: dict[str, str]
    targets: dict[str, str]
    matrix: np.ndarray
    folds: list[list[int]]
    rows: np.ndarray
    cols: np.ndarray
    raw: np.ndarray
    labels: np.ndarray


def decode(
    drugs: dict,
    targets: dict,
    matrix: np.ndarray,
    dev: list,
    test: list,
    dataset: str,
    expected_count: int,
) -> Benchmark:
    """Map observed-pair ordinals to matrix coordinates in published dictionary order."""
    from .splits import check_partition

    if matrix.shape != (len(drugs), len(targets)) or np.isinf(matrix).any():
        raise ValueError("Matrix shape or nonfinite affinity error")
    rows, cols = np.where(~np.isnan(matrix))
    raw = matrix[rows, cols]
    if len(raw) != expected_count:
        raise ValueError("Observed count differs from benchmark contract")
    if dataset == "davis":
        if np.any(raw <= 0):
            raise ValueError("Nonpositive DAVIS Kd")
        labels = 9.0 - np.log10(raw)
    elif dataset == "kiba":
        labels = raw.copy()
    else:
        raise ValueError("Unknown benchmark")
    folds = check_partition(dev, test, len(raw))
    return Benchmark(drugs, targets, matrix, folds, rows, cols, raw, labels)


def load(root: Path, cfg: dict, name: str, source: str) -> Benchmark:
    spec = cfg["datasets"][name]
    folder = source_path(root, source, cfg["sources"][source]["revision"], name)
    files = {}
    for path, entry in spec["files"].items():
        body = (folder / path).read_bytes()
        verify(body, entry, source)
        files[path] = body
    entities = [
        json.loads(files[path], object_pairs_hook=ordered_entities)
        for path in ("ligands_can.txt", "proteins.txt")
    ]
    if not all(isinstance(x, dict) for x in entities):
        raise ValueError("Expected ordered dictionary")
    matrix = legacy_matrix(files["Y"], tuple(spec["expected_shape"]))
    return decode(
        *entities,
        matrix,
        json.loads(files["folds/train_fold_setting1.txt"]),
        json.loads(files["folds/test_fold_setting1.txt"]),
        name,
        spec["expected_observed"],
    )


def export(root: Path, b: Benchmark, dataset: str) -> None:
    """Write separate entity tables and development/test partitions; verify idempotent retries."""
    parent = root / "data/processed/v1"
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / dataset
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        stage = Path(temp) / dataset
        stage.mkdir()
        np.save(stage / "affinity_raw.npy", b.matrix, allow_pickle=False)
        drug_ids, target_ids = list(b.drugs), list(b.targets)
        for name, header, entities in [
            ("drugs", ["drug_id", "smiles"], b.drugs),
            ("targets", ["target_id", "sequence"], b.targets),
        ]:
            with (stage / f"{name}.csv").open("w", encoding="utf-8", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(header)
                writer.writerows(entities.items())
        for split, indices in [
            ("development", enumerate(b.folds[:5])),
            ("test", [(None, b.folds[5])]),
        ]:
            with (stage / f"{split}.csv").open("w", encoding="utf-8", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(
                    [
                        "sample_index",
                        "drug_id",
                        "target_id",
                        "row_idx",
                        "col_idx",
                        "affinity_raw",
                        "affinity",
                        "split",
                        "dev_fold",
                    ]
                )
                for fold, ordered_indices in indices:
                    for i in ordered_indices:
                        r, c = b.rows[i], b.cols[i]
                        writer.writerow(
                            [
                                i,
                                drug_ids[r],
                                target_ids[c],
                                r,
                                c,
                                b.raw[i],
                                b.labels[i],
                                split,
                                fold,
                            ]
                        )
        if dest.exists():
            for f in stage.iterdir():
                if (
                    hashlib.sha256(f.read_bytes()).digest()
                    != hashlib.sha256((dest / f.name).read_bytes()).digest()
                ):
                    raise ValueError("Processed snapshot conflict; inspect existing output")
        else:
            stage.rename(dest)
