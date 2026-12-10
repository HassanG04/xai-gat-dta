"""CPU-only installation smoke check on a synthetic molecule."""

import numpy as np
from rdkit import Chem


def test_cpu_stack():
    assert np.log10(100.0) == 2
    assert Chem.MolFromSmiles("CCO").GetNumAtoms() == 3
