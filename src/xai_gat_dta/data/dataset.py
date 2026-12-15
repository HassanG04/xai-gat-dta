"""Model-ready DTA records. Construct from verified rows; never silently drops samples."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from xai_gat_dta.features.molecular import gatv2_graph_from_smiles, graphdta_graph_from_smiles

_GRAPHDTA_RESIDUES = "ABCDEFGHIKLMNOPQRSTUVWXYZ"


def graphdta_sequence_tokens(sequence: str, max_length: int = 1000) -> Tensor:
    """Pinned GraphDTA 1-based residue coding, zero padding, fixed length."""
    if not sequence:
        raise ValueError("GraphDTA sequence must be non-empty")
    unknown = set(sequence) - set(_GRAPHDTA_RESIDUES)
    if unknown:
        raise ValueError(f"Unsupported GraphDTA amino-acid codes: {sorted(unknown)}")
    ids = [_GRAPHDTA_RESIDUES.index(residue) + 1 for residue in sequence[:max_length]]
    return torch.tensor(ids + [0] * (max_length - len(ids)), dtype=torch.long)


@dataclass(frozen=True)
class DTARecord:
    sample_index: int
    drug_id: str
    target_id: str
    smiles: str
    sequence: str
    affinity: float


class DTADataset(Dataset):
    """Pairs supplied benchmark rows with cached entity representations."""

    def __init__(self, records: Sequence[DTARecord], proteins: dict[str, Tensor] | None, schema: str,
                 *, protein_sequences: dict[str, str] | None = None):
        if schema not in {"graphdta", "gatv2"}:
            raise ValueError("schema must be graphdta or gatv2")
        if not records:
            raise ValueError("DTA dataset cannot be empty")
        if schema == "gatv2" and protein_sequences is None:
            raise ValueError("GATv2 requires the target_id-to-sequence mapping for embedding validation")
        indices = [r.sample_index for r in records]
        if len(set(indices)) != len(indices):
            raise ValueError("Duplicate sample_index values")
        self.records = tuple(records)
        self.schema = schema
        graph_fn = graphdta_graph_from_smiles if schema == "graphdta" else gatv2_graph_from_smiles
        drug_graphs: dict[str, Data] = {}
        smiles_by_id: dict[str, str] = {}
        validated_embeddings: set[str] = set()
        for record in records:
            if not torch.isfinite(torch.tensor(record.affinity)):
                raise ValueError(f"Non-finite affinity for sample {record.sample_index}")
            if schema == "gatv2" and (proteins is None or record.target_id not in proteins):
                raise KeyError(f"Missing protein embedding for target {record.target_id}")
            if schema == "gatv2" and protein_sequences.get(record.target_id) != record.sequence:
                raise ValueError(f"Protein sequence does not match target_id {record.target_id}")
            if record.drug_id in smiles_by_id and record.smiles != smiles_by_id[record.drug_id]:
                raise ValueError(f"Conflicting SMILES for drug_id {record.drug_id}")
            smiles_by_id[record.drug_id] = record.smiles
            if record.drug_id not in drug_graphs:
                drug_graphs[record.drug_id] = graph_fn(record.smiles, molecule_id=record.drug_id)
            if schema == "gatv2":
                emb = proteins[record.target_id]
                if record.target_id not in validated_embeddings:
                    if emb.ndim != 2 or not torch.isfinite(emb).all():
                        raise ValueError(f"Invalid protein embedding for target {record.target_id}")
                    validated_embeddings.add(record.target_id)
        self.drug_graphs = drug_graphs
        self.proteins = proteins or {}
        self.protein_sequences = protein_sequences or {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        row = self.records[index]
        protein = (graphdta_sequence_tokens(row.sequence) if self.schema == "graphdta"
                   else self.proteins[row.target_id])
        return {"graph": self.drug_graphs[row.drug_id], "protein": protein,
                "target": torch.tensor(row.affinity, dtype=torch.float32),
                "sample_index": row.sample_index, "drug_id": row.drug_id, "target_id": row.target_id}


def collate_dta(samples: list[dict]) -> dict:
    if not samples:
        raise ValueError("Cannot collate an empty sample list")
    graphs = Batch.from_data_list([s["graph"] for s in samples])
    if samples[0]["protein"].ndim == 1:
        if any(s["protein"].shape != samples[0]["protein"].shape for s in samples):
            raise ValueError("GraphDTA token sequences must have equal fixed lengths")
        return {"graph": graphs, "protein": torch.stack([s["protein"] for s in samples]),
                "target": torch.stack([s["target"] for s in samples]),
                "sample_index": torch.tensor([s["sample_index"] for s in samples]),
                "drug_id": [s["drug_id"] for s in samples], "target_id": [s["target_id"] for s in samples]}
    lengths = [s["protein"].shape[0] for s in samples]
    widths = {s["protein"].shape[1] for s in samples}
    if len(widths) != 1 or any(n < 1 for n in lengths):
        raise ValueError("Protein embedding dimensions/lengths are invalid")
    proteins = torch.zeros((len(samples), max(lengths), widths.pop()), dtype=torch.float32)
    mask = torch.zeros((len(samples), max(lengths)), dtype=torch.bool)
    for i, sample in enumerate(samples):
        n = sample["protein"].shape[0]
        proteins[i, :n] = sample["protein"].float()
        mask[i, :n] = True
    return {"graph": graphs, "protein": proteins, "protein_mask": mask,
            "target": torch.stack([s["target"] for s in samples]),
            "sample_index": torch.tensor([s["sample_index"] for s in samples]),
            "drug_id": [s["drug_id"] for s in samples], "target_id": [s["target_id"] for s in samples]}
