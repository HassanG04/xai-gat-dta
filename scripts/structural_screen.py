"""Offline development-only screen against three predeclared public kinase domains."""

import hashlib
import json
import sys
from pathlib import Path

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xai_gat_dta.data.benchmark import load_development_fold

REF = ROOT / "artifacts/reference-structures"
# PDB, accession, CCD code, ligand number, offset to canonical residue numbering, exact ligand.
TARGETS = {
    "1M17": ("P00533", "AQ4", 999, 24, "AAKJLRGGTJKAMG-UHFFFAOYSA-N"),
    "1XKK": ("P00533", "FMM", 91, 0, "BCFGMOOMADDAQU-UHFFFAOYSA-N"),
    "2HYY": ("P00519", "STI", 600, 0, "KTUFNOKKBVMGRW-UHFFFAOYSA-N"),
}
PINS = {
    "1M17.pdb": "5b020cd186307d657de80611793554b074f6936a3443d33f81d9b1a58004962e",
    "1XKK.pdb": "7e71a04a1d40d11a374ebcce6b4fd9ba90b3c4e4a60fd20a90188032d400e7ec",
    "2HYY.pdb": "a1ec29a9e9e93e5332849061d6db0bb4a987fba15de11a984081e8ee0f34c244",
    "P00519.fasta": "f28f5df82a7b04e5a51dc63582a0ce7a41459f6c221e8efa24313fe7e550cc12",
    "P00533.fasta": "684e2da1f3ef05d0ce90d0aefe9125c6f7e9cdcfeac27ae72ed35243b64a73e8",
}


def reference(filename):
    raw = (REF / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[filename]:
        raise ValueError("Changed reference file")
    return raw.decode().splitlines()


def screen(dataset):
    # Load the development table through the existing authorization and checksum guard.
    folds = {}
    for f in range(5):
        _, rows, _ = load_development_fold(ROOT, dataset, f)
        folds[f] = rows
    drugs, targets = {}, {}
    for rows in folds.values():
        for r in rows:
            if r.drug_id not in drugs:
                drugs[r.drug_id] = Chem.MolToInchiKey(Chem.MolFromSmiles(r.smiles))
            targets[r.target_id] = r.sequence
    for pdb, (acc, lig, number, offset, ik) in TARGETS.items():
        seq = "".join(reference(acc + ".fasta")[1:])
        d = {k for k, v in drugs.items() if v == ik}
        same_sequence = {k for k, v in targets.items() if v == seq}
        expected = acc if dataset == "kiba" else {"P00533": "EGFR", "P00519": "ABL1"}[acc]
        t = same_sequence & {expected}
        matches = [
            (f, r) for f, rows in folds.items() for r in rows if r.drug_id in d and r.target_id in t
        ]
        print(
            dataset,
            pdb,
            "drug matches",
            len(d),
            "sequence matches",
            len(same_sequence),
            "exact identifier matches",
            len(t),
            "development pairs",
            len(matches),
            flush=True,
        )
        yield pdb, matches


if __name__ == "__main__":
    for dataset in ("davis", "kiba"):
        for pdb, matches in screen(dataset):
            print(
                json.dumps(
                    {"dataset": dataset, "pdb": pdb, "eligible_folds": [f for f, _ in matches]}
                )
            )
