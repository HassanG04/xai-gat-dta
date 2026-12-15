from dataclasses import dataclass


@dataclass(frozen=True)
class DTARecord:
    sample_index: int
    drug_id: str
    target_id: str
    smiles: str
    sequence: str
    affinity: float
