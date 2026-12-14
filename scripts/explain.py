"""Create one test-partition GATv2 explanation after benchmark authorization."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_gat_dta.data.authorization import require_benchmark_authorization
from xai_gat_dta.data.benchmark import load_benchmark_records
from xai_gat_dta.explain import (
    grouped_shap_values,
    integrated_gradients,
    molecular_protein_groups,
)
from xai_gat_dta.features.molecular import gatv2_graph_from_smiles, parse_smiles
from xai_gat_dta.features.protein_esm import ESMEmbeddingService
from xai_gat_dta.models import GATv2DTA
from xai_gat_dta.visualization import (
    save_group_attributions,
    save_molecule_attributions,
    save_residue_attributions,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", choices=["davis", "kiba"])
parser.add_argument("--sample-index", type=int, required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--shap", action="store_true", help="Also run bounded grouped permutation SHAP")
parser.add_argument("--shap-residue-window", type=int, default=16)
parser.add_argument("--shap-max-evals", type=int, default=128)
parser.add_argument("--ig-steps", type=int, default=128)
args = parser.parse_args()
repo = Path.cwd()
require_benchmark_authorization(repo, args.dataset)
records, targets = load_benchmark_records(repo, args.dataset, 0, "test")
matches = [record for record in records if record.sample_index == args.sample_index]
if len(matches) != 1:
    raise ValueError("Requested sample_index must identify exactly one test record")
record = matches[0]
protein = ESMEmbeddingService(Path("artifacts/esm_cache")).embed(record.sequence).unsqueeze(0)
graph = Batch.from_data_list([gatv2_graph_from_smiles(record.smiles, molecule_id=record.drug_id)])
mask = torch.ones(protein.shape[:2], dtype=torch.bool)
checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
model = GATv2DTA(**checkpoint.get("model_config", {}))
model.load_state_dict(checkpoint["model"])
explanation = integrated_gradients(model, graph, protein, mask, steps=args.ig_steps)
canonical_atom_scores = explanation["atom_features"].sum(-1).detach().numpy()
mapping = graph.canonical_to_input_atom.cpu().numpy()
atom_scores = np.zeros(len(mapping), dtype=float)
atom_scores[mapping] = canonical_atom_scores

mol = parse_smiles(record.smiles)
inverse = np.empty(len(mapping), dtype=int)
inverse[mapping] = np.arange(len(mapping))
edge_scores = explanation["bond_features"].sum(-1).detach().numpy()
edges = graph.edge_index.cpu().numpy()
directed = {}
for idx, (u, v) in enumerate(edges.T):
    directed[(int(u), int(v))] = float(edge_scores[idx])
bond_scores = []
for bond in mol.GetBonds():
    u, v = int(inverse[bond.GetBeginAtomIdx()]), int(inverse[bond.GetEndAtomIdx()])
    bond_scores.append((directed[(u, v)] + directed[(v, u)]) / 2)
args.output_dir.mkdir(parents=True, exist_ok=True)
save_molecule_attributions(record.smiles, atom_scores, args.output_dir / "molecule_ig.png", bond_scores)
save_residue_attributions(record.sequence, explanation["protein_residues"].squeeze(0).detach().numpy(),
                          args.output_dir / "protein_residues_ig.png")
np.savez(args.output_dir / "ig_values.npz", atom=atom_scores, bond=bond_scores,
         protein=explanation["protein_residues"].squeeze(0).detach().numpy(),
         completeness_delta=explanation["completeness_delta"].detach().numpy())
if args.shap:
    values = torch.cat((graph.x.reshape(-1), graph.edge_attr.reshape(-1), protein.reshape(-1)))
    groups, labels = molecular_protein_groups(graph, protein,
                                              residue_window=args.shap_residue_window)
    atom_end = graph.x.numel()
    bond_end = atom_end + graph.edge_attr.numel()

    def predict_flat(flat):
        local = graph.clone()
        local.x = flat[:atom_end].reshape_as(graph.x)
        local.edge_attr = flat[atom_end:bond_end].reshape_as(graph.edge_attr)
        sequence_values = flat[bond_end:].reshape_as(protein)
        with torch.no_grad():
            return model(local, sequence_values, mask)[0]

    shap_values, base_value, _ = grouped_shap_values(
        predict_flat, values, torch.zeros_like(values), groups, max_evals=args.shap_max_evals
    )
    save_group_attributions(labels, shap_values, args.output_dir / "grouped_shap.png")
    np.savez(args.output_dir / "grouped_shap_values.npz", labels=np.asarray(labels),
             values=shap_values, base_value=base_value)
