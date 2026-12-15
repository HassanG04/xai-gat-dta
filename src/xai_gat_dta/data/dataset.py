"""Model-ready DTA records. Construct from verified rows; never silently drops samples."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset
from torch_geometric.data import Batch

from xai_gat_dta.features.molecular import gatv2_graph_from_smiles, graphdta_graph_from_smiles

from .records import DTARecord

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


ATT_PROTEIN = "ACBEDGFIHKMLONQPSRUTWVYXZ"
ATT_SMILES = r"(.02468@BDFHLNPRTVZ\bdfhlnrt#%)+-/13579=ACEGIKMOSUWY[]acegimosuy"


# The published alphabet assigns period to 2. Index 34 is slash.
def encode(text, vocab, width):
    if not text or set(text[:width]) - set(vocab):
        raise ValueError("Empty or unsupported sequence")
    return torch.tensor(
        [vocab.index(x) + 1 for x in text[:width]] + [0] * max(0, width - len(text))
    )


class DTADataset(Dataset):
    """Cache deterministic tokens and graph inputs, never learned representations."""

    def __init__(self, records: Sequence[DTARecord], schema: str):
        if schema not in {"graphdta", "gatv2", "attentiondta"} or not records:
            raise ValueError("Invalid dataset or schema")
        if len({r.sample_index for r in records}) != len(records):
            raise ValueError("Duplicate sample_index values")
        self.records = tuple(records)
        self.schema = schema
        self.drugs = {}
        self.targets = {}
        smiles, seq = {}, {}
        for r in records:
            if not torch.isfinite(torch.tensor(r.affinity)):
                raise ValueError("Non-finite affinity")
            if (
                smiles.setdefault(r.drug_id, r.smiles) != r.smiles
                or seq.setdefault(r.target_id, r.sequence) != r.sequence
            ):
                raise ValueError("Conflicting SMILES or sequence for entity ID")
            if r.drug_id not in self.drugs:
                if schema == "attentiondta":
                    drug = encode(r.smiles, ATT_SMILES, 100)
                else:
                    fn = (
                        graphdta_graph_from_smiles
                        if schema == "graphdta"
                        else gatv2_graph_from_smiles
                    )
                    drug = fn(r.smiles, molecule_id=r.drug_id)
                self.drugs[r.drug_id] = drug
            if r.target_id not in self.targets:
                if schema == "graphdta":
                    tokens = graphdta_sequence_tokens(r.sequence)
                elif schema == "attentiondta":
                    tokens = encode(r.sequence, ATT_PROTEIN, 1200)
                else:
                    tokens = encode(r.sequence, _GRAPHDTA_RESIDUES, len(r.sequence))
                self.targets[r.target_id] = tokens

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        return {
            "graph": self.drugs[r.drug_id],
            "protein": self.targets[r.target_id],
            "target": torch.tensor(r.affinity, dtype=torch.float32),
            "schema": self.schema,
            "sample_index": r.sample_index,
            "drug_id": r.drug_id,
            "target_id": r.target_id,
        }


def collate_dta(samples):
    if len({s["schema"] for s in samples}) != 1:
        raise ValueError("Expected a nonempty, single-schema batch")
    schema = samples[0]["schema"]
    drugs = [s["graph"] for s in samples]
    batch = {
        k: [s[k] for s in samples]
        for k in ("drug_id", "target_id", "sample_index", "protein", "target")
    }
    batch["graph"] = torch.stack(drugs) if schema == "attentiondta" else Batch.from_data_list(drugs)
    batch["sample_index"] = torch.tensor(batch["sample_index"])
    batch["target"] = torch.stack(batch["target"])
    batch["protein"] = torch.nn.utils.rnn.pad_sequence(batch["protein"], batch_first=True)
    if schema == "gatv2":
        batch["protein_mask"] = batch["protein"].ne(0)
    return batch
