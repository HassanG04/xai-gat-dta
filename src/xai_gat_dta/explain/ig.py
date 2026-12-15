"""Single-pair explanations. Interpolate continuous features with topology held fixed."""

import torch
from captum.attr import IntegratedGradients


def inputs(model, graph, protein, mask=None):
    model.eval()
    sequence_model = isinstance(graph, torch.Tensor)
    with torch.no_grad():
        x = model.drug_embed(graph)[0] if sequence_model else graph.x
        edge = graph.edge_attr if mask is not None else x.new_empty((0, 0))
        emb = model.embedding_xt(protein)
    if protein.size(0) != 1:
        raise ValueError("Explain exactly one pair")
    pieces = (x, edge, emb)
    flat = torch.cat([t.flatten() for t in pieces])

    def unpack(row):
        return [v.view_as(t) for v, t in zip(row.split([t.numel() for t in pieces]), pieces)]

    def forward(rows):
        predictions = []
        for row in rows.view(-1, flat.numel()):
            drug, bonds, residues = unpack(row)
            if sequence_model:
                y = model.forward_embedded(drug.unsqueeze(0), residues)
            else:
                local = graph.clone()
                local.x = drug
                if mask is None:
                    y = model.forward_embedded(local, residues)
                else:
                    local.edge_attr = bonds
                    y = model.forward_embedded(local, residues, mask)
            predictions.append(y)
        return torch.cat(predictions)

    return flat, forward, unpack


def integrated_gradients(model, graph, protein, protein_mask=None, *, steps=128):
    if steps < 2:
        raise ValueError("At least two integration steps are required")
    flat, forward, unpack = inputs(model, graph, protein, protein_mask)
    scores, delta = IntegratedGradients(forward).attribute(
        flat[None, :], n_steps=steps, internal_batch_size=4, return_convergence_delta=True
    )
    if not torch.isfinite(scores).all() or not torch.isfinite(delta).all():
        raise FloatingPointError("Invalid attribution")
    atom, bond, res = unpack(scores[0])
    return {
        "atom_features": atom,
        "bond_features": bond,
        "protein_residues": res.sum(-1),
        "completeness_delta": delta,
        "canonical_to_input_atom": getattr(graph, "canonical_to_input_atom", None),
    }
