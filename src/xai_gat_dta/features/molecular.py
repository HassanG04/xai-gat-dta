"""Versioned RDKit molecular graph representations for DTA models."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from rdkit import Chem
from torch import Tensor
from torch_geometric.data import Batch, Data

GRAPHDTA_SCHEMA_VERSION = "graphdta-atom78-v1"
GATV2_SCHEMA_VERSION = "gatv2-atom44-bond14-v1"
GRAPHDTA_ATOM_FEATURE_DIM = 78
GATV2_ATOM_FEATURE_DIM = 44
GATV2_BOND_FEATURE_DIM = 14

# These categories and their order match GraphDTA's pinned create_data.py.
_GRAPHDTA_ELEMENTS = (
    "C",
    "N",
    "O",
    "S",
    "F",
    "Si",
    "P",
    "Cl",
    "Br",
    "Mg",
    "Na",
    "Ca",
    "Fe",
    "As",
    "Al",
    "I",
    "B",
    "V",
    "K",
    "Tl",
    "Yb",
    "Sb",
    "Sn",
    "Ag",
    "Pd",
    "Co",
    "Se",
    "Ti",
    "Zn",
    "H",
    "Li",
    "Ge",
    "Cu",
    "Au",
    "Ni",
    "Cd",
    "In",
    "Mn",
    "Zr",
    "Cr",
    "Pt",
    "Hg",
    "Pb",
    "Unknown",
)
_GRAPHDTA_DEGREES = tuple(range(11))
_GRAPHDTA_HYDROGENS = tuple(range(11))
_GRAPHDTA_IMPLICIT_VALENCES = tuple(range(11))

# Proposed schema v1. The group ordering is part of the serialized model contract.
_GATV2_ELEMENTS = (
    "C",
    "N",
    "O",
    "S",
    "P",
    "F",
    "Cl",
    "Br",
    "I",
    "B",
    "Si",
    "other",
)
_GATV2_DEGREES = tuple(range(6))  # Index 5 represents 5+.
_GATV2_CHARGES = ("<=-2", -1, 0, 1, ">=2")
_GATV2_HYBRIDIZATIONS = (
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
    "other/unspecified",
)
_GATV2_HYDROGENS = tuple(range(5))  # Index 4 represents 4+.
_GATV2_VALENCES = tuple(range(5))  # Index 4 represents 4+.
_GATV2_CHIRALITY = (
    Chem.ChiralType.CHI_UNSPECIFIED,
    Chem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
)

_GATV2_BOND_TYPES = (
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
    "other",
)
_GATV2_BOND_STEREO = (
    Chem.BondStereo.STEREONONE,
    Chem.BondStereo.STEREOANY,
    Chem.BondStereo.STEREOZ,
    Chem.BondStereo.STEREOE,
    Chem.BondStereo.STEREOCIS,
    Chem.BondStereo.STEREOTRANS,
    "other/unspecified",
)


def parse_smiles(smiles: str) -> Chem.Mol:
    """Parse one sanitized SMILES string without changing its atom order.

    Surrounding whitespace is rejected instead of stripped so malformed input is
    never silently repaired. RDKit sanitization is enabled; no hydrogens are added.
    """
    if not isinstance(smiles, str):
        raise TypeError(f"SMILES must be str, received {type(smiles).__name__}")
    if not smiles or not smiles.strip():
        raise ValueError("SMILES must be a non-empty string")
    if smiles != smiles.strip():
        raise ValueError("SMILES must not have leading or trailing whitespace")

    try:
        molecule = Chem.MolFromSmiles(smiles, sanitize=True)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"RDKit could not sanitize SMILES {smiles!r}: {exc}") from exc
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    if molecule.GetNumAtoms() == 0:
        raise ValueError(f"SMILES produced an empty molecule: {smiles!r}")
    return molecule


def _one_hot(
    value: object, categories: Sequence[object], *, unknown: int | None = None
) -> list[float]:
    """Encode one categorical value; optionally route misses to an unknown slot."""
    try:
        index = categories.index(value)
    except ValueError:
        if unknown is None:
            raise ValueError(
                f"Value {value!r} is outside feature categories {categories!r}"
            ) from None
        index = unknown
    return [float(i == index) for i in range(len(categories))]


def _bucket(value: int, max_exact: int) -> int:
    """Map nonnegative integer quantities to exact bins and a final overflow bin."""
    if value < 0:
        raise ValueError(f"Expected a nonnegative atom property, received {value}")
    return min(value, max_exact)


def graphdta_atom_features(atom: Chem.Atom) -> list[float]:
    """Return GraphDTA's original 78D atom vector and sum normalization."""
    symbol = atom.GetSymbol()
    symbol_feature = _one_hot(symbol, _GRAPHDTA_ELEMENTS, unknown=len(_GRAPHDTA_ELEMENTS) - 1)
    # GraphDTA deliberately raises for degree outside 0..10; it has no unknown bin.
    degree = atom.GetDegree()
    if degree not in _GRAPHDTA_DEGREES:
        raise ValueError(f"GraphDTA atom degree {degree} is outside 0..10")
    degree_feature = _one_hot(degree, _GRAPHDTA_DEGREES)
    hydrogen_feature = _one_hot(
        atom.GetTotalNumHs(), _GRAPHDTA_HYDROGENS, unknown=len(_GRAPHDTA_HYDROGENS) - 1
    )
    # Keep the original API/semantics for compatibility with the pinned source.
    implicit_valence_feature = _one_hot(
        atom.GetValence(Chem.ValenceType.IMPLICIT)
        if hasattr(Chem, "ValenceType")
        else atom.GetImplicitValence(),
        _GRAPHDTA_IMPLICIT_VALENCES,
        unknown=len(_GRAPHDTA_IMPLICIT_VALENCES) - 1,
    )
    aromatic_feature = [float(atom.GetIsAromatic())]
    features = (
        symbol_feature
        + degree_feature
        + hydrogen_feature
        + implicit_valence_feature
        + aromatic_feature
    )
    if len(features) != GRAPHDTA_ATOM_FEATURE_DIM:
        raise RuntimeError(
            f"GraphDTA feature contract produced {len(features)} values, expected 78"
        )
    total = sum(features)
    if total <= 0:
        raise RuntimeError("GraphDTA atom feature vector has a nonpositive normalization sum")
    return [value / total for value in features]


def gatv2_atom_features(atom: Chem.Atom) -> list[float]:
    """Return the proposed schema-v1 44D one-hot/binary atom feature vector."""
    symbol = atom.GetSymbol()
    element = _one_hot(symbol, _GATV2_ELEMENTS, unknown=len(_GATV2_ELEMENTS) - 1)
    degree = _one_hot(_bucket(atom.GetDegree(), 5), _GATV2_DEGREES)

    charge = atom.GetFormalCharge()
    charge_category: object
    if charge <= -2:
        charge_category = "<=-2"
    elif charge >= 2:
        charge_category = ">=2"
    else:
        charge_category = charge
    formal_charge = _one_hot(charge_category, _GATV2_CHARGES)

    hybridization = atom.GetHybridization()
    if hybridization not in _GATV2_HYBRIDIZATIONS[:-1]:
        hybridization = "other/unspecified"
    hybridization_feature = _one_hot(hybridization, _GATV2_HYBRIDIZATIONS)
    hydrogen = _one_hot(_bucket(atom.GetTotalNumHs(), 4), _GATV2_HYDROGENS)
    valence = _one_hot(_bucket(atom.GetTotalValence(), 4), _GATV2_VALENCES)
    aromatic = [float(atom.GetIsAromatic())]
    in_ring = [float(atom.IsInRing())]

    chirality = atom.GetChiralTag()
    if chirality not in _GATV2_CHIRALITY:
        chirality = Chem.ChiralType.CHI_UNSPECIFIED
    chirality_feature = _one_hot(chirality, _GATV2_CHIRALITY)

    features = (
        element
        + degree
        + formal_charge
        + hybridization_feature
        + hydrogen
        + valence
        + aromatic
        + in_ring
        + chirality_feature
    )
    if len(features) != GATV2_ATOM_FEATURE_DIM:
        raise RuntimeError(f"GATv2 atom schema produced {len(features)} values, expected 44")
    return features


def gatv2_bond_features(bond: Chem.Bond) -> list[float]:
    """Return the proposed schema-v1 14D one-hot/binary bond feature vector."""
    bond_type = bond.GetBondType()
    if bond_type not in _GATV2_BOND_TYPES[:-1]:
        bond_type = "other"
    bond_type_feature = _one_hot(bond_type, _GATV2_BOND_TYPES)

    stereo = bond.GetStereo()
    if stereo not in _GATV2_BOND_STEREO[:-1]:
        stereo = "other/unspecified"
    stereo_feature = _one_hot(stereo, _GATV2_BOND_STEREO)
    conjugated = [float(bond.GetIsConjugated())]
    in_ring = [float(bond.IsInRing())]
    features = bond_type_feature + stereo_feature + conjugated + in_ring
    if len(features) != GATV2_BOND_FEATURE_DIM:
        raise RuntimeError(f"GATv2 bond schema produced {len(features)} values, expected 14")
    return features


def _edge_tensors(molecule: Chem.Mol, *, with_attributes: bool) -> tuple[Tensor, Tensor | None]:
    edges: list[tuple[int, int]] = []
    attributes: list[list[float]] = []
    for bond in molecule.GetBonds():
        source = bond.GetBeginAtomIdx()
        target = bond.GetEndAtomIdx()
        edges.extend(((source, target), (target, source)))
        if with_attributes:
            feature = gatv2_bond_features(bond)
            attributes.extend((feature, feature.copy()))

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    if not with_attributes:
        edge_attr = None
    elif attributes:
        edge_attr = torch.tensor(attributes, dtype=torch.float32)
    else:
        edge_attr = torch.empty((0, GATV2_BOND_FEATURE_DIM), dtype=torch.float32)
    return edge_index, edge_attr


def _make_graph(
    molecule: Chem.Mol,
    smiles: str,
    *,
    schema_version: str,
    atom_features: list[list[float]],
    with_bond_features: bool,
    molecule_id: str | None,
    canonical_smiles: str,
    canonical_to_input_atom: Sequence[int],
) -> Data:
    num_nodes = molecule.GetNumAtoms()
    edge_index, edge_attr = _edge_tensors(molecule, with_attributes=with_bond_features)
    data = Data(
        x=torch.tensor(atom_features, dtype=torch.float32),
        edge_index=edge_index,
        num_nodes=num_nodes,
        atom_order=torch.arange(num_nodes, dtype=torch.long),
        canonical_to_input_atom=torch.tensor(canonical_to_input_atom, dtype=torch.long),
        atom_atomic_numbers=torch.tensor(
            [atom.GetAtomicNum() for atom in molecule.GetAtoms()], dtype=torch.long
        ),
        atom_symmetry_class=torch.tensor(
            Chem.CanonicalRankAtoms(molecule, breakTies=False, includeChirality=True),
            dtype=torch.long,
        ),
        smiles=smiles,
        canonical_smiles=canonical_smiles,
        molecule_id=molecule_id,
        feature_schema=schema_version,
    )
    if with_bond_features:
        data.edge_attr = edge_attr
    return data


def graphdta_graph_from_smiles(smiles: str, *, molecule_id: str | None = None) -> Data:
    """Create the pinned GraphDTA graph after its canonical isomeric SMILES step."""
    input_molecule = parse_smiles(smiles)
    canonical_smiles = Chem.MolToSmiles(input_molecule, canonical=True, isomericSmiles=True)
    molecule = parse_smiles(canonical_smiles)
    mapping = input_molecule.GetSubstructMatch(molecule, useChirality=True)
    if len(mapping) != molecule.GetNumAtoms() or sorted(mapping) != list(
        range(input_molecule.GetNumAtoms())
    ):
        raise ValueError(
            "Could not establish a complete stereochemistry-preserving canonical atom map"
        )
    features = [graphdta_atom_features(atom) for atom in molecule.GetAtoms()]
    return _make_graph(
        molecule,
        smiles,
        schema_version=GRAPHDTA_SCHEMA_VERSION,
        atom_features=features,
        with_bond_features=False,
        molecule_id=molecule_id,
        canonical_smiles=canonical_smiles,
        canonical_to_input_atom=mapping,
    )


def gatv2_graph_from_smiles(smiles: str, *, molecule_id: str | None = None) -> Data:
    """Create the proposed GATv2 graph (44D atoms, directed 14D bond attributes)."""
    input_molecule = parse_smiles(smiles)
    canonical_smiles = Chem.MolToSmiles(input_molecule, canonical=True, isomericSmiles=True)
    molecule = parse_smiles(canonical_smiles)
    # The query atom order is canonical; each tuple value is its matched input atom.
    mapping = input_molecule.GetSubstructMatch(molecule, useChirality=True)
    if len(mapping) != molecule.GetNumAtoms() or sorted(mapping) != list(
        range(input_molecule.GetNumAtoms())
    ):
        raise ValueError(
            "Could not establish a complete stereochemistry-preserving canonical-to-input atom map"
        )
    features = [gatv2_atom_features(atom) for atom in molecule.GetAtoms()]
    return _make_graph(
        molecule,
        smiles,
        schema_version=GATV2_SCHEMA_VERSION,
        atom_features=features,
        with_bond_features=True,
        molecule_id=molecule_id,
        canonical_smiles=canonical_smiles,
        canonical_to_input_atom=mapping,
    )


def batch_molecular_graphs(graphs: Sequence[Data]) -> Batch:
    """Batch compatible molecular graphs while retaining per-graph and atom metadata."""
    if not graphs:
        raise ValueError("At least one molecular graph is required for batching")
    schemas = {graph.feature_schema for graph in graphs}
    if len(schemas) != 1:
        raise ValueError(f"Cannot batch mixed molecular feature schemas: {sorted(schemas)}")
    if not schemas.issubset({GRAPHDTA_SCHEMA_VERSION, GATV2_SCHEMA_VERSION}):
        raise ValueError(f"Unsupported molecular feature schema: {schemas}")
    for graph in graphs:
        if graph.x.ndim != 2 or graph.edge_index.shape[0] != 2:
            raise ValueError("Molecular graph has invalid x or edge_index shape")
        expected_width = (
            GATV2_ATOM_FEATURE_DIM
            if graph.feature_schema == GATV2_SCHEMA_VERSION
            else GRAPHDTA_ATOM_FEATURE_DIM
        )
        if graph.x.dtype != torch.float32 or graph.x.shape[1] != expected_width:
            raise ValueError("Molecular graph has invalid node feature dtype or width")
        if graph.edge_index.dtype != torch.long or graph.atom_order.dtype != torch.long:
            raise TypeError("edge_index and atom_order must use torch.int64")
        if graph.num_nodes != graph.x.shape[0] or graph.atom_order.shape != (graph.num_nodes,):
            raise ValueError("Molecular graph node metadata is inconsistent")
        if graph.atom_atomic_numbers.shape != (graph.num_nodes,):
            raise ValueError("Molecular graph atomic-number metadata is inconsistent")
        if (
            graph.canonical_to_input_atom.dtype != torch.long
            or graph.canonical_to_input_atom.shape != (graph.num_nodes,)
        ):
            raise ValueError("Canonical-to-input atom mapping has invalid shape or dtype")
        if not torch.equal(
            torch.sort(graph.canonical_to_input_atom).values,
            torch.arange(graph.num_nodes, device=graph.canonical_to_input_atom.device),
        ):
            raise ValueError("Canonical-to-input atom mapping must be a complete atom permutation")
        if graph.atom_symmetry_class.dtype != torch.long or graph.atom_symmetry_class.shape != (
            graph.num_nodes,
        ):
            raise ValueError("Atom symmetry-class metadata is inconsistent")
        if not torch.equal(
            graph.atom_order, torch.arange(graph.num_nodes, device=graph.atom_order.device)
        ):
            raise ValueError("atom_order must preserve the molecule-local RDKit atom ordering")
        if graph.edge_index.numel() and (
            int(graph.edge_index.min()) < 0 or int(graph.edge_index.max()) >= graph.num_nodes
        ):
            raise ValueError("Molecular graph contains an out-of-range edge index")
        if graph.feature_schema == GATV2_SCHEMA_VERSION:
            if (
                graph.edge_attr is None
                or graph.edge_attr.shape != (graph.edge_index.shape[1], GATV2_BOND_FEATURE_DIM)
                or graph.edge_attr.dtype != torch.float32
            ):
                raise ValueError("GATv2 edge attributes do not align with edge_index")
        elif graph.edge_attr is not None:
            raise ValueError("GraphDTA-compatible graphs must not contain bond attributes")
    return Batch.from_data_list(list(graphs))
