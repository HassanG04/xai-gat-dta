"""Captum Integrated Gradients helpers for fixed-topology GATv2 inputs."""

from __future__ import annotations

import torch


def integrated_gradients(model, graph, protein, protein_mask, *, steps: int = 128):
    try:
        from captum.attr import IntegratedGradients
    except ImportError as exc:
        raise RuntimeError("Install requirements-xai.txt to use Integrated Gradients") from exc
    if steps < 2:
        raise ValueError("At least two integration steps are required")
    model.eval()

    atom_shape, bond_shape, protein_shape = graph.x.shape, graph.edge_attr.shape, protein.shape
    flat_input = torch.cat((graph.x.reshape(-1), graph.edge_attr.reshape(-1), protein.reshape(-1)))
    flat_input = flat_input.unsqueeze(0).requires_grad_(True)
    atom_end = graph.x.numel()
    bond_end = atom_end + graph.edge_attr.numel()

    def forward(flat_features):
        rows = flat_features.reshape(-1, flat_input.shape[1])
        outputs = []
        for row in rows:
            atom_features = row[:atom_end].reshape(atom_shape)
            bond_features = row[atom_end:bond_end].reshape(bond_shape)
            residue_embeddings = row[bond_end:].reshape(protein_shape)
            local = graph.clone()
            local.x = atom_features
            local.edge_attr = bond_features
            outputs.append(model(local, residue_embeddings, protein_mask).reshape(-1))
        return torch.cat(outputs)

    attribution, delta = IntegratedGradients(forward).attribute(
        flat_input, baselines=torch.zeros_like(flat_input), n_steps=steps,
        return_convergence_delta=True
    )
    flat_attr = attribution.reshape(-1)
    attrs = (flat_attr[:atom_end].reshape(atom_shape),
             flat_attr[atom_end:bond_end].reshape(bond_shape),
             flat_attr[bond_end:].reshape(protein_shape))
    if any(not torch.isfinite(a).all() for a in attrs) or not torch.isfinite(delta).all():
        raise FloatingPointError("IG returned non-finite attribution values")
    return {"atom_features": attrs[0], "bond_features": attrs[1],
            "protein_residues": attrs[2].sum(-1), "completeness_delta": delta,
            "atom_order": graph.atom_order.detach().clone(),
            "canonical_to_input_atom": graph.canonical_to_input_atom.detach().clone()}
