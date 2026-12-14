"""Controlled grouped permutation-Shapley approximation for model input groups."""

from __future__ import annotations

import torch


def molecular_protein_groups(graph, protein: torch.Tensor, *, residue_window: int = 16):
    """Build disjoint atom, chemical-bond, and contiguous protein-window feature groups."""
    if residue_window < 1:
        raise ValueError("residue_window must be positive")
    atom_count = graph.x.numel()
    bond_count = graph.edge_attr.numel()
    groups, labels = [], []
    atom_width = graph.x.shape[1]
    for atom in range(graph.x.shape[0]):
        groups.append(torch.arange(atom * atom_width, (atom + 1) * atom_width))
        labels.append(f"atom:{atom}")
    edge_pairs = {}
    for idx, (u, v) in enumerate(graph.edge_index.t().tolist()):
        edge_pairs.setdefault(tuple(sorted((u, v))), []).append(idx)
    bond_width = graph.edge_attr.shape[1]
    for edge_key, edge_ids in sorted(edge_pairs.items()):
        indices = []
        for edge in edge_ids:
            start = atom_count + edge * bond_width
            indices.extend(range(start, start + bond_width))
        groups.append(torch.tensor(indices, dtype=torch.long))
        labels.append(f"bond:{edge_key[0]}-{edge_key[1]}")
    protein_offset = atom_count + bond_count
    for start in range(0, protein.shape[1], residue_window):
        end = min(protein.shape[1], start + residue_window)
        groups.append(torch.arange(protein_offset + start * protein.shape[2],
                                   protein_offset + end * protein.shape[2]))
        labels.append(f"residues:{start}-{end - 1}")
    return groups, labels


def grouped_permutation_shapley(predict, values: torch.Tensor, baseline: torch.Tensor,
                                groups: list[torch.Tensor], *, permutations: int = 32, seed: int = 17):
    """Estimate group contributions by permutation paths; groups are explicit flat indices.

    This is a sampled permutation-Shapley estimator, not unrestricted Kernel SHAP. `predict`
    accepts a perturbed tensor and returns one scalar prediction.
    """
    if values.shape != baseline.shape or permutations < 1:
        raise ValueError("values/baseline shapes must match and permutations must be positive")
    flat, base = values.reshape(-1), baseline.reshape(-1)
    covered: list[int] = []
    for group in groups:
        indices = group.reshape(-1).tolist()
        if not indices or any(i < 0 or i >= flat.numel() for i in indices):
            raise ValueError("Group contains empty or out-of-range feature indices")
        covered.extend(indices)
    if len(set(covered)) != len(covered):
        raise ValueError("Feature groups must not overlap")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    contributions = torch.zeros(len(groups), dtype=torch.float64)
    for _ in range(permutations):
        order = torch.randperm(len(groups), generator=rng).tolist()
        state = base.clone()
        previous = float(predict(state.reshape_as(values)).detach())
        for group_id in order:
            index = groups[group_id].reshape(-1).to(flat.device)
            state[index] = flat[index]
            current = float(predict(state.reshape_as(values)).detach())
            contributions[group_id] += current - previous
            previous = current
    return (contributions / permutations).to(values.device, dtype=values.dtype)


def grouped_shap_values(predict, values: torch.Tensor, baseline: torch.Tensor,
                        groups: list[torch.Tensor], *, max_evals: int = 128):
    """Use SHAP's permutation explainer over explicit groups, with a fixed baseline.

    The explainer sees one binary coalition feature per supplied group. The callback
    expands each coalition to original model coordinates. It is intentionally bounded
    and does not invoke unrestricted Kernel SHAP over atom/residue embedding dimensions.
    """
    try:
        import numpy as np
        import shap
    except ImportError as exc:
        raise RuntimeError("Install requirements-xai.txt to use SHAP") from exc
    flat, base = values.detach().reshape(-1), baseline.detach().reshape(-1)
    group_indices = [g.reshape(-1).to(flat.device) for g in groups]
    covered = [int(i) for group in group_indices for i in group.tolist()]
    if not groups or len(set(covered)) != len(covered):
        raise ValueError("SHAP groups must be nonempty and disjoint")

    def coalition_predict(coalitions):
        output = []
        for coalition in np.asarray(coalitions):
            state = base.clone()
            for i, active in enumerate(coalition):
                if active >= .5:
                    indices = group_indices[i]
                    state[indices] = flat[indices]
            output.append(float(predict(state.reshape_as(values)).detach()))
        return np.asarray(output)

    masker = shap.maskers.Independent(np.zeros((1, len(groups)), dtype=np.float32))
    explainer = shap.PermutationExplainer(coalition_predict, masker)
    explanation = explainer(np.ones((1, len(groups)), dtype=np.float32),
                            max_evals=max(max_evals, 2 * len(groups) + 1))
    return explanation.values[0], explanation.base_values[0], explanation.data[0]
