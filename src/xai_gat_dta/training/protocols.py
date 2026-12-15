"""Split utilities. No training seed changes the benchmark order."""

import hashlib

import numpy as np
import torch

SEEDS = (42, 123, 2026)


def tcbb_indices(order, *, inner=None):
    """Pass sample ordinals in original TCBB file order.

    The reference inner random_split consumes the global torch RNG. For exact
    comparisons supply verified validation ordinals from that run. An independent
    seed is only a demonstration of the split sizes.
    """
    if len(order) < 10 or len(set(order)) != len(order):
        raise ValueError("Need at least ten distinct ordered ordinals")
    data = np.asarray(order, dtype=np.int64).copy()
    np.random.RandomState(4321).shuffle(data)
    size = len(data) // 5
    rng = torch.Generator().manual_seed(4321)
    for i in range(5):
        start, end = i * size, (i + 1) * size if i < 4 else len(data)
        test = data[start:end].tolist()
        pool = np.concatenate((data[:start], data[end:])).tolist()
        n = int(0.2 * len(pool))
        if inner is None:
            shuffled = torch.randperm(len(pool), generator=rng).tolist()
            valid = [pool[j] for j in shuffled[-n:]]
        else:
            valid = inner[i]
        held = set(valid)
        if len(valid) != n or len(held) != n or not held.issubset(pool):
            raise ValueError("Invalid TCBB validation membership")
        yield [x for x in pool if x not in held], valid, test


def verified_tcbb(order, proof, expected_count):
    """Check a reviewed order mapping without accessing affinity records."""
    digest = hashlib.sha256(np.asarray(order, dtype="<i8").tobytes()).hexdigest()
    if (
        not proof.get("permission_reference")
        or not proof.get("reviewer")
        or not proof.get("source_revision")
        or proof.get("order_sha256") != digest
        or not proof.get("membership_verified")
        or len(order) != expected_count
        or set(order) != set(range(expected_count))
        or len(proof.get("validation", [])) != 5
    ):
        raise PermissionError("TCBB permission, row mapping, or membership unverified")
    return list(tcbb_indices(order, inner=proof["validation"]))
