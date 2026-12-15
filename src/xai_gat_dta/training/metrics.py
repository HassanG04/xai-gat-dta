"""Regression metrics used by training and final evaluation."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr


def concordance_index(y_true, y_pred) -> float:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_pred, dtype=float).reshape(-1)
    if y.shape != p.shape or len(y) < 2:
        raise ValueError("CI requires equally sized arrays with at least two observations")
    ranks = np.searchsorted(np.unique(p), p) + 1
    order = np.argsort(y, kind="mergesort")
    tree = np.zeros(int(ranks.max()) + 1, dtype=np.int64)

    def prefix(index):
        total = 0
        while index:
            total += tree[index]
            index -= index & -index
        return total

    def insert(index):
        while index < len(tree):
            tree[index] += 1
            index += index & -index

    concordant = comparable = 0
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and y[order[end]] == y[order[cursor]]:
            end += 1
        group = ranks[order[cursor:end]]
        previous = cursor
        for rank in group:
            less_or_equal = prefix(int(rank))
            less = prefix(int(rank) - 1)
            concordant += less + 0.5 * (less_or_equal - less)
        comparable += previous * len(group)
        for rank in group:
            insert(int(rank))
        cursor = end
    return float(concordant / comparable) if comparable else float("nan")


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_pred, dtype=float).reshape(-1)
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Metrics need equal-length finite arrays")
    residual = y - p
    mse = float(np.mean(residual**2))
    total = float(np.sum((y - y.mean()) ** 2))
    return {
        "r2": 1 - float(residual @ residual) / total if total else float("nan"),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(residual))),
        "ci": concordance_index(y, p),
        "pearson": float(pearsonr(y, p).statistic) if np.std(y) and np.std(p) else float("nan"),
        "spearman": float(spearmanr(y, p).statistic) if np.std(y) and np.std(p) else float("nan"),
    }
