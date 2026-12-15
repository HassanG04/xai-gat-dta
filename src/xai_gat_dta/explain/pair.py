"""Attribution maps, permutation diagnostics and external contact-set evaluation."""

import hashlib
import json
import re

import numpy as np
import torch
from rdkit import Chem

from ..data.dataset import DTADataset, collate_dta
from ..models import representation_schema
from ..visualization import (
    save_group_attributions,
    save_molecule_attributions,
    save_residue_attributions,
)
from .grouped import grouped_permutation_shapley
from .ig import inputs, integrated_gradients


def fragment_groups(mol, groups, labels):
    """Merge atom groups along intact BRICS fragments without changing model topology."""
    from rdkit.Chem import BRICS

    cuts = [mol.GetBondBetweenAtoms(a, b).GetIdx() for (a, b), _ in BRICS.FindBRICSBonds(mol)]
    if not cuts:
        return groups, labels
    parts = Chem.GetMolFrags(Chem.FragmentOnBonds(mol, cuts, addDummies=False))
    atoms = {
        int(label.split(":")[1]): idx
        for idx, label in zip(groups, labels)
        if label.startswith("atom:")
    }
    merged, names = [], []
    for fragment in parts:
        present = sorted(i for i in fragment if i in atoms)
        if present:
            merged.append(torch.cat([atoms[i] for i in present]))
            names.append("fragment:" + ",".join(map(str, present)))
    for idx, label in zip(groups, labels):
        if not label.startswith("atom:"):
            merged.append(idx)
            names.append(label)
    return merged, names


def atom_spans(smiles):
    spans = [m.span() for m in re.finditer(r"\[[^\]]+\]|Cl|Br|[BCNOPSFIbcnops*]", smiles)]
    if len(spans) != Chem.MolFromSmiles(smiles).GetNumAtoms():
        raise ValueError("Ambiguous SMILES to atom mapping")
    return spans


def contact_check(record, residues, evidence, k=10):
    """Require a curated mapping into this exact sequence, using 1-based reference positions."""
    if (
        evidence["drug_id"] != record.drug_id
        or evidence["target_id"] != record.target_id
        or evidence["sequence_sha256"] != hashlib.sha256(record.sequence.encode()).hexdigest()
        or evidence["smiles"] != record.smiles
        or not evidence["mapping_evidence"]
        or not re.fullmatch(r"[0-9A-Za-z]{4}", evidence["pdb"])
        or not evidence["chain"]
        or not evidence["ligand"]
        or not evidence["uniprot"]
    ):
        raise ValueError("Unverified structure mapping")
    contacts = set()
    for site in evidence["contacts"]:
        i = site["position"] - 1
        if not 0 <= i < len(record.sequence) or site["residue"] != record.sequence[i]:
            raise ValueError("Invalid residue mapping")
        contacts.add(i)
    if not contacts or k < 1 or len(residues) > len(record.sequence):
        raise ValueError("Missing mapped contacts or invalid coverage")
    top = set(np.argsort(-np.abs(residues), kind="stable")[:k])
    visible = {i for i in contacts if i < len(residues)}
    return {
        "pdb": evidence["pdb"],
        "uniprot": evidence["uniprot"],
        "contacts": len(contacts),
        "visible": len(visible),
        "hits": len(contacts & top),
        "k": len(top),
        "expected_random_hits": len(top) * len(visible) / len(residues),
        "recall": len(contacts & top) / len(contacts),
    }


def explain_pair(model, name, record, out, *, steps=128, permutations=16, window=16, evidence=None):
    if window < 1:
        raise ValueError("Invalid window")
    model.cpu().eval()
    out.mkdir(parents=True, exist_ok=True)
    batch = collate_dta([DTADataset([record], representation_schema(name))[0]])
    g, p, mask = batch["graph"], batch["protein"], batch.get("protein_mask")
    ig = integrated_gradients(model, g, p, mask, steps=steps)
    flat, forward, unpack = inputs(model, g, p, mask)
    x, edge, emb = unpack(flat)
    n = min(len(record.sequence), p.size(1))
    residues = ig["protein_residues"][0, :n].detach().numpy()
    atom = ig["atom_features"].sum(-1).detach().numpy()
    mol = Chem.MolFromSmiles(record.smiles)
    bonds = None
    groups, labels = [], []

    def add(start, end, label):
        if start < end:
            groups.append(torch.arange(start, end))
            labels.append(label)

    if name == "attentiondta":
        spans = atom_spans(record.smiles)
        atom_scores = np.array([atom[a:b].sum() for a, b in spans])
        end = min(len(record.smiles), x.size(0))
        for i, (a, b) in enumerate(spans):
            add(a * x.size(1), min(end, b) * x.size(1), f"atom:{i}")
        syntax = [j for j in range(end) if not any(a <= j < b for a, b in spans)]
        if syntax:
            groups.append(
                torch.cat([torch.arange(j * x.size(1), (j + 1) * x.size(1)) for j in syntax])
            )
            labels.append("SMILES syntax")
    else:
        mapping = g.canonical_to_input_atom.tolist()
        atom_scores = np.zeros(len(mapping))
        atom_scores[mapping] = atom
        for i, original in enumerate(mapping):
            add(i * x.size(1), (i + 1) * x.size(1), f"atom:{original}")
        if edge.numel():
            bonds = np.zeros(mol.GetNumBonds())
            indices = [[] for _ in bonds]
            for j, (u, v) in enumerate(g.edge_index.t().tolist()):
                i = mol.GetBondBetweenAtoms(mapping[u], mapping[v]).GetIdx()
                bonds[i] += float(ig["bond_features"][j].sum())
                start = x.numel() + j * edge.size(1)
                indices[i].extend(range(start, start + edge.size(1)))
            for i, idx in enumerate(indices):
                groups.append(torch.tensor(idx))
                labels.append(f"bond:{i}")
    groups, labels = fragment_groups(mol, groups, labels)
    offset = x.numel() + edge.numel()
    for a in range(0, n, window):
        b = min(n, a + window)
        add(offset + a * emb.size(2), offset + b * emb.size(2), f"residues:{a + 1}-{b}")
    with torch.no_grad():

        def predict(z):
            return forward(z).squeeze()

        base = torch.zeros_like(flat)
        runs = [
            grouped_permutation_shapley(
                predict, flat, base, groups, permutations=permutations, seed=s
            )
            for s in (42, 123)
        ]
        values = (runs[0] + runs[1]) / 2
        order = values.abs().argsort(descending=True)
        count = max(1, len(order) // 5)

        def change(ids):
            state = flat.clone()
            for i in ids:
                state[groups[i]] = 0
            return abs(float(predict(flat) - predict(state)))

        stats = {
            "model": name,
            "sample_index": record.sample_index,
            "prediction": float(predict(flat)),
            "ig_delta": float(ig["completeness_delta"].item()),
            "shap_delta": float(values.sum() - predict(flat) + predict(base)),
            "repeat_mean_abs_difference": float((runs[0] - runs[1]).abs().mean()),
            "top_change": change(order[:count]),
            "bottom_change": change(order[-count:]),
            "random_change": change(
                torch.randperm(len(order), generator=torch.Generator().manual_seed(42))[:count]
            ),
            "protein_coverage": n / len(record.sequence),
            "groups": dict(zip(labels, values.tolist())),
        }
    if name == "attentiondta":
        stats.update(
            smiles_coverage=end / len(record.smiles),
            syntax_ig=float(atom[syntax].sum()),
            unobserved_atoms=[i for i, (a, b) in enumerate(spans) if b > end],
        )
    if evidence is not None:
        stats["biological_validation"] = contact_check(record, residues, evidence)
    save_molecule_attributions(record.smiles, atom_scores, out / "molecule_ig.png", bonds)
    save_residue_attributions(record.sequence[:n], residues, out / "protein_ig.png")
    save_group_attributions(labels, values.numpy(), out / "shap.png")
    np.savez(
        out / "ig.npz", atoms=atom_scores, residues=residues, bonds=[] if bonds is None else bonds
    )
    (out / "diagnostics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    return stats
