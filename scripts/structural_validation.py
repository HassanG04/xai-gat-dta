"""Map verified PLIP contacts locally. Evaluate only when the matching validation fits exist."""

import argparse
import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from rdkit import Chem
from structural_screen import REF, ROOT, TARGETS, reference, screen

AA = dict(
    zip(
        [
            "ALA",
            "ARG",
            "ASN",
            "ASP",
            "CYS",
            "GLU",
            "GLN",
            "GLY",
            "HIS",
            "ILE",
            "LEU",
            "LYS",
            "MET",
            "PHE",
            "PRO",
            "SER",
            "THR",
            "TRP",
            "TYR",
            "VAL",
        ],
        "ARNDCEQGHILKMFPSTWYV",
    )
)


def mapped_contacts(pdb, record):
    acc, lig, number, offset, expected = TARGETS[pdb]
    lines = reference(pdb + ".pdb")
    seq = "".join(reference(acc + ".fasta")[1:])
    report = (REF / pdb / (pdb + "_report.xml")).read_bytes()
    root = ET.fromstring(report)
    if (
        root.findtext("pdbid") != pdb
        or root.findtext("plipversion") != "3.0.0"
        or record.sequence != seq
        or record.target_id not in (acc, "EGFR" if acc == "P00533" else "ABL1")
    ):
        raise ValueError("Structure or target mismatch")
    sites = [
        s
        for s in root.findall("bindingsite")
        if s.findtext("identifiers/hetid") == lig
        and s.findtext("identifiers/chain") == "A"
        and int(s.findtext("identifiers/position")) == number
    ]
    if len(sites) != 1 or sites[0].findtext("identifiers/inchikey").strip() != expected:
        raise ValueError("Unresolved PLIP site")
    site = sites[0]
    mol = Chem.MolFromSmiles(record.smiles)
    if Chem.MolToInchiKey(mol) != expected:
        raise ValueError("Ligand mismatch")
    # Build the CCD ligand heavy-atom graph directly from the pinned PDB serials and CONECT.
    atoms = [
        s
        for s in lines
        if s.startswith("HETATM")
        and s[17:20].strip() == lig
        and s[21] == "A"
        and int(s[22:26]) == number
        and s[76:78].strip() != "H"
    ]
    serial = {int(s[6:11]): i for i, s in enumerate(atoms)}
    edges = set()
    for line in lines:
        if not line.startswith("CONECT"):
            continue
        a, *others = map(int, line[6:].split())
        if a in serial:
            edges.update(tuple(sorted((serial[a], serial[b]))) for b in others if b in serial)
    template = Chem.RWMol()
    for s in atoms:
        z = Chem.GetPeriodicTable().GetAtomicNumber(s[76:78].strip().title())
        template.AddAtom(Chem.AtomFromSmarts(f"[#{z}]"))
    for a, b in sorted(edges):
        template.AddBond(a, b, Chem.BondType.UNSPECIFIED)
    if len(serial) != mol.GetNumAtoms() or len(edges) != mol.GetNumBonds():
        raise ValueError("Incomplete heavy-atom graph")
    maps = mol.GetSubstructMatches(template.GetMol(), uniquify=False, maxMatches=1001)
    if not maps or len(maps) > 1000:
        raise ValueError("No bounded complete mapping")
    mapping = min(maps)
    dbref = next(
        line.split() for line in lines if line.startswith("DBREF ") and line.split()[2] == "A"
    )
    start, end = int(dbref[3]), int(dbref[4])
    if dbref[6] != acc or int(dbref[8]) != start + offset or int(dbref[9]) != end + offset:
        raise ValueError("Unexpected numbering")
    observed = {
        int(s[22:26]) + offset: AA[s[17:20]]
        for s in lines
        if s.startswith("ATOM  ")
        and s[21] == "A"
        and start <= int(s[22:26]) <= end
        and s[12:16].strip() == "CA"
    }
    coverage = len(observed) / (end - start + 1)
    if coverage < 0.8 or any(seq[i - 1] != letter for i, letter in observed.items()):
        raise ValueError("Insufficient domain coverage or mismatch")
    contacts = []
    for group in site.find("interactions"):
        for entry in group:
            pos = int(entry.findtext("resnr")) + offset
            if (
                entry.findtext("reschain") != "A"
                or pos not in observed
                or AA[entry.findtext("restype")] != seq[pos - 1]
            ):
                raise ValueError("Unmapped residue")
            ids = {
                int(i.text)
                for i in entry.iter()
                if i.tag
                in (
                    "ligcarbonidx",
                    "donoridx",
                    "acceptoridx",
                    "donor_idx",
                    "acceptor_idx",
                    "don_idx",
                    "acc_idx",
                )
            }
            ids.update(int(i.text) for i in entry.findall("lig_idx_list/idx"))
            serials = sorted(ids & serial.keys())
            if not serials:
                raise ValueError(f"Missing ligand contact atom in {group.tag}")
            contacts.append(
                {
                    "type": entry.tag,
                    "position": pos,
                    "residue": seq[pos - 1],
                    "serials": serials,
                    "atoms": [mapping[serial[a]] for a in serials],
                }
            )
    if not contacts:
        raise ValueError("No contacts")
    return {
        "pdb": pdb,
        "uniprot": acc,
        "chain": "A",
        "ligand": lig,
        "number": number,
        "domain_coverage": coverage,
        "possible_maps": len(maps),
        "contacts": contacts,
        "plip_sha256": hashlib.sha256(report).hexdigest(),
    }


def overlap(scores, contacts, k):
    x = np.asarray(scores)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or not contacts or k < 1:
        raise ValueError("Invalid attribution or contacts")
    ranks = np.argsort(-np.abs(x), kind="stable")[:k]
    hits = len(set(ranks) & contacts)
    visible = len(contacts & set(range(len(x))))
    expected = len(ranks) * visible / len(x)
    return {
        "k": len(ranks),
        "n": len(x),
        "hits": hits,
        "contacts": len(contacts),
        "visible": visible,
        "precision": hits / len(ranks),
        "recall": hits / len(contacts),
        "random_expectation": expected,
        "enrichment": hits / expected if expected else None,
    }


def evaluate(study, dest, d, fold, record, evidence):
    import cv_explanations as xai
    import repeated_development as cv

    from xai_gat_dta.explain.pair import explain_pair

    _, val, _ = load_validation(d, fold)
    atoms = {atom for c in evidence["contacts"] for atom in c["atoms"]}
    residues = {c["position"] - 1 for c in evidence["contacts"]}
    results = []
    for seed in cv.SEEDS:
        for arm in cv.MODELS:
            model, name, _, digest = xai.source(study, (seed, fold, d, arm), len(val), False)
            folder = dest / str(seed) / arm
            stats = explain_pair(model, name, record, folder, steps=128, permutations=16, window=32)
            if stats.get("smiles_coverage", 1) < 1:
                raise ValueError("Truncated SMILES require separate adjudication")
            with np.load(folder / "ig.npz", allow_pickle=False) as data:
                results.append(
                    {
                        "model": arm,
                        "seed": seed,
                        "sha256": digest,
                        "atoms": overlap(data["atoms"], atoms, math.ceil(len(data["atoms"]) / 5)),
                        "residues": overlap(data["residues"], residues, 10),
                    }
                )
    return results


def load_validation(d, fold):
    from xai_gat_dta.data.benchmark import load_development_fold

    return load_development_fold(ROOT, d, fold)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    if args.output.resolve().parent != (ROOT / "artifacts").resolve():
        parser.error("Choose a new ignored local artifact directory")
    if args.study and (
        args.study.resolve().parent != (ROOT / "artifacts").resolve()
        or not (args.study / "summary.json").exists()
    ):
        parser.error("Use only a completed local CV study")
    args.output.mkdir(exist_ok=False)
    results = []
    for dataset in ("davis", "kiba"):
        for pdb, matches in screen(dataset):
            for fold, record in matches:
                mapped = mapped_contacts(pdb, record)
                folder = args.output / dataset / pdb / str(record.sample_index)
                folder.mkdir(parents=True)
                (folder / "mapping.json").write_text(json.dumps(mapped, indent=2))
                print(
                    pdb,
                    fold,
                    len(mapped["contacts"]),
                    mapped["possible_maps"],
                    mapped["domain_coverage"],
                    flush=True,
                )
                if args.study:
                    values = evaluate(args.study, folder, dataset, fold, record, mapped)
                    results.append(
                        {"dataset": dataset, "structure": pdb, "fold": fold, "results": values}
                    )
    if args.study:
        (args.output / "overlap.json").write_text(json.dumps(results, indent=2, allow_nan=False))
