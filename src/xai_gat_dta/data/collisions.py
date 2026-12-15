"""Count equivalent inputs without using any held-out labels."""

from collections import defaultdict
from functools import lru_cache

from rdkit import Chem


def collision_report(folds):
    @lru_cache(None)
    def structure(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid SMILES")
        return Chem.MolToSmiles(mol, isomericSmiles=True)

    keys = {
        "structure_sequence": lambda r: (structure(r.smiles), r.sequence),
        "graphdta": lambda r: (structure(r.smiles), r.sequence[:1000]),
        "attentiondta": lambda r: (r.smiles[:100], r.sequence[:1200]),
        "gatv2": lambda r: (structure(r.smiles), r.sequence),
    }
    result = {}
    for name, key in keys.items():
        groups = [{key(r) for r in fold} for fold in folds]
        dev = groups[:5]
        labels = defaultdict(set)
        originals = defaultdict(set)
        for i, fold in enumerate(folds):
            for r in fold:
                k = key(r)
                if i < 5:
                    labels[k].add(r.affinity)
                originals[k].add(
                    (r.smiles if name == "attentiondta" else structure(r.smiles), r.sequence)
                )
        result[name] = {
            "train_validation_shared_keys": [
                len(s & set().union(*(dev[:i] + dev[i + 1 :]))) for i, s in enumerate(dev)
            ],
            "development_test_shared_keys": len(set().union(*dev) & groups[5]),
            "conflicting_development_keys": sum(len(v) > 1 for v in labels.values()),
            "additional_truncation_collisions": sum(len(v) > 1 for v in originals.values()),
        }
    targets = {r.sequence for f in folds for r in f}
    drugs = {r.smiles for f in folds for r in f}
    result["truncated_unique_fraction"] = {
        "graphdta_protein": sum(len(x) > 1000 for x in targets) / len(targets),
        "attentiondta_protein": sum(len(x) > 1200 for x in targets) / len(targets),
        "attentiondta_smiles": sum(len(x) > 100 for x in drugs) / len(drugs),
    }
    return result
