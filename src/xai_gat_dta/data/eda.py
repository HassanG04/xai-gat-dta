"""Summarize development labels and report integrity diagnostics without dropping rows."""

from collections import Counter
from itertools import combinations

import numpy as np
from rdkit import Chem, rdBase

from .preprocess import Benchmark


def distribution(values) -> dict:
    a = np.asarray(values, dtype=float)
    quantiles = np.quantile(a, [0, 0.25, 0.5, 0.75, 1])
    return dict(
        n=len(a),
        mean=float(a.mean()),
        std_population=float(a.std()),
        **dict(zip(("min", "q25", "median", "q75", "max"), map(float, quantiles))),
    )


def summarize(b: Benchmark) -> dict:
    dev = np.concatenate(b.folds[:5])
    structures = []
    with rdBase.BlockLogs():
        for smiles in b.drugs.values():
            mol = Chem.MolFromSmiles(smiles)
            structures.append(None if mol is None else Chem.MolToSmiles(mol, isomericSmiles=True))
    sequences = list(b.targets.values())
    smiles = list(b.drugs.values())
    alphabet = set("ACDEFGHIKLMNPQRSTVWY")
    partitions = []
    for fold in b.folds:
        drugs = set(map(int, b.rows[fold]))
        proteins = set(map(int, b.cols[fold]))
        partitions.append(
            {
                "drug_ids": drugs,
                "protein_ids": proteins,
                "structures": {structures[i] for i in drugs} - {None},
                "sequences": {sequences[i] for i in proteins},
            }
        )
    overlaps = []
    for i, j in combinations(range(6), 2):
        overlaps.append(
            dict(
                left=i,
                right=j,
                **{key: len(partitions[i][key] & partitions[j][key]) for key in partitions[i]},
            )
        )
    dev_drugs = set(b.rows[dev])
    dev_targets = set(b.cols[dev])
    return {
        "schema_version": 1,
        "rdkit_version": rdBase.rdkitVersion,
        "shape": list(b.matrix.shape),
        "missing_fraction": float(np.isnan(b.matrix).mean()),
        "development_affinity": distribution(b.labels[dev]),
        "development_unique_smiles_lengths": distribution([len(smiles[i]) for i in dev_drugs]),
        "development_unique_protein_lengths": distribution(
            [len(sequences[i]) for i in dev_targets]
        ),
        "all_entity_quality": {
            "invalid_smiles": structures.count(None),
            "duplicate_structure_excess": sum(
                n - 1 for s, n in Counter(structures).items() if s is not None
            ),
            "duplicate_sequence_excess": len(sequences) - len(set(sequences)),
            "sequences_with_nonstandard_residues": sum(bool(set(s) - alphabet) for s in sequences),
        },
        "fold_sizes": list(map(len, b.folds)),
        "pairwise_entity_overlap": overlaps,
    }
