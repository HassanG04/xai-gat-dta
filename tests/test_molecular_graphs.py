"""Synthetic tests for versioned molecular graph construction and batching."""

import pytest
import torch
from rdkit import Chem, rdBase
from torch_geometric.nn import GATv2Conv

from xai_gat_dta.features.molecular import (
    GATV2_ATOM_FEATURE_DIM,
    GATV2_BOND_FEATURE_DIM,
    GATV2_SCHEMA_VERSION,
    GRAPHDTA_ATOM_FEATURE_DIM,
    GRAPHDTA_SCHEMA_VERSION,
    batch_molecular_graphs,
    gatv2_atom_features,
    gatv2_bond_features,
    gatv2_graph_from_smiles,
    graphdta_atom_features,
    graphdta_graph_from_smiles,
    parse_smiles,
)


def test_parse_valid_smiles_preserves_rdkit_atom_order():
    molecule = parse_smiles("OCC")
    assert molecule.GetNumAtoms() == 3
    assert [atom.GetAtomicNum() for atom in molecule.GetAtoms()] == [8, 6, 6]


@pytest.mark.parametrize("smiles", [None, "", "   ", " CCO", "CCO ", "C1(" ])
def test_parse_rejects_invalid_or_empty_smiles(smiles):
    with pytest.raises((TypeError, ValueError)):
        parse_smiles(smiles)


def test_single_carbon_is_an_explicit_zero_edge_graph():
    graph = gatv2_graph_from_smiles("C", molecule_id="single-carbon")
    assert graph.num_nodes == 1
    assert graph.x.shape == (1, GATV2_ATOM_FEATURE_DIM)
    assert graph.edge_index.shape == (2, 0)
    assert graph.edge_attr.shape == (0, GATV2_BOND_FEATURE_DIM)
    assert graph.atom_order.tolist() == [0]
    assert graph.atom_atomic_numbers.tolist() == [6]
    assert graph.feature_schema == GATV2_SCHEMA_VERSION


def test_graphdta_c_atom_vector_matches_78d_groups_and_sum_normalization():
    graph = graphdta_graph_from_smiles("C")
    features = graph.x[0]
    assert features.shape == (GRAPHDTA_ATOM_FEATURE_DIM,)
    assert graph.feature_schema == GRAPHDTA_SCHEMA_VERSION
    # A nonaromatic carbon activates four of the five original feature groups.
    assert torch.isclose(features.sum(), torch.tensor(1.0))
    assert torch.count_nonzero(features).item() == 4
    assert torch.allclose(features[features != 0], torch.full((4,), 0.25))
    assert "edge_attr" not in graph


def test_graphdta_unknown_element_maps_to_original_unknown_category():
    molecule = Chem.MolFromSmiles("[Xe]")
    assert molecule is not None
    features = graphdta_atom_features(molecule.GetAtomWithIdx(0))
    assert len(features) == 78
    assert features[43] > 0


_REFERENCE_ELEMENTS = (
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca",
    "Fe", "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag",
    "Pd", "Co", "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd",
    "In", "Mn", "Zr", "Cr", "Pt", "Hg", "Pb", "Unknown",
)


def _pinned_graphdta_reference(atom):
    """Small test-only transcription of pinned create_data.py::atom_features."""
    def one_hot(value, categories):
        if value not in categories:
            raise ValueError(f"Reference strict category miss: {value!r}")
        return [float(value == category) for category in categories]

    def one_hot_unknown(value, categories):
        if value not in categories:
            value = categories[-1]
        return [float(value == category) for category in categories]

    values = (
        one_hot_unknown(atom.GetSymbol(), _REFERENCE_ELEMENTS)
        + one_hot(atom.GetDegree(), list(range(11)))
        + one_hot_unknown(atom.GetTotalNumHs(), list(range(11)))
        + one_hot_unknown(atom.GetImplicitValence(), list(range(11)))
        + [float(atom.GetIsAromatic())]
    )
    total = sum(values)
    return [value / total for value in values]


@pytest.mark.parametrize(
    "smiles",
    [
        "C",
        "CCO",
        "c1ccccc1",
        "[NH4+]",
        "N[C@@H](C)C(=O)O",
        "C=C",
        "C#N",
        "CC.O",
        "[Xe]",
    ],
)
def test_graphdta_matches_pinned_reference_after_upstream_canonicalization(smiles):
    # Pinned GraphDTA create_data.py canonicalizes ligand SMILES before smile_to_graph.
    with rdBase.BlockLogs():
        parsed = Chem.MolFromSmiles(smiles, sanitize=True)
        canonical_smiles = Chem.MolToSmiles(parsed, canonical=True, isomericSmiles=True)
        canonical_molecule = Chem.MolFromSmiles(canonical_smiles, sanitize=True)
        expected_x = torch.tensor(
            [_pinned_graphdta_reference(atom) for atom in canonical_molecule.GetAtoms()],
            dtype=torch.float32,
        )
        actual = graphdta_graph_from_smiles(smiles)
    assert torch.equal(actual.x, expected_x)
    assert actual.smiles == smiles
    assert actual.canonical_smiles == canonical_smiles
    assert actual.num_nodes == canonical_molecule.GetNumAtoms()
    expected_edges = {
        directed
        for bond in canonical_molecule.GetBonds()
        for directed in (
            (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
            (bond.GetEndAtomIdx(), bond.GetBeginAtomIdx()),
        )
    }
    actual_edges = {tuple(edge) for edge in actual.edge_index.t().tolist()}
    assert actual_edges == expected_edges
    assert actual.atom_atomic_numbers.tolist() == [
        atom.GetAtomicNum() for atom in canonical_molecule.GetAtoms()
    ]


def test_proposed_atom_schema_width_and_groupwise_one_hot_encoding():
    molecule = parse_smiles("C")
    features = gatv2_atom_features(molecule.GetAtomWithIdx(0))
    assert len(features) == GATV2_ATOM_FEATURE_DIM
    assert sum(features[:12]) == 1
    assert sum(features[12:18]) == 1
    assert sum(features[18:23]) == 1
    assert sum(features[23:29]) == 1
    assert sum(features[29:34]) == 1
    assert sum(features[34:39]) == 1
    assert features[39:41] == [0.0, 0.0]
    assert sum(features[41:44]) == 1


def test_proposed_bond_feature_width_and_one_hot_groups():
    bond = parse_smiles("CC").GetBondWithIdx(0)
    features = gatv2_bond_features(bond)
    assert len(features) == GATV2_BOND_FEATURE_DIM
    assert sum(features[:5]) == 1
    assert sum(features[5:12]) == 1
    assert features[12:] == [0.0, 0.0]


def test_aromatic_benzene_has_aromatic_atoms_bonds_and_ring_flags():
    graph = gatv2_graph_from_smiles("c1ccccc1")
    assert graph.x.shape == (6, 44)
    assert graph.edge_index.shape == (2, 12)
    assert torch.all(graph.x[:, 39] == 1)
    assert torch.all(graph.x[:, 40] == 1)
    # Bond type aromatic is position 4 in the 5D bond-type group.
    assert torch.all(graph.edge_attr[:, 3] == 1)
    assert torch.all(graph.edge_attr[:, 5] == 1)  # STEREONONE.


def test_charged_atom_feature_and_metadata_are_retained():
    graph = gatv2_graph_from_smiles("[NH4+]")
    assert graph.x.shape == (1, 44)
    assert graph.x[0, 21].item() == 1.0  # Formal charge +1 category.
    assert graph.atom_atomic_numbers.tolist() == [7]


def test_stereochemistry_is_encoded_on_atom():
    graph = gatv2_graph_from_smiles("N[C@@H](C)C(=O)O")
    chirality_group = graph.x[:, 41:44]
    assert torch.any(chirality_group[:, 1:] == 1)
    assert torch.all(chirality_group.sum(dim=1) == 1)


def test_equivalent_isomeric_smiles_have_identical_canonical_graph_features():
    equivalent = [
        "N[C@@H](C)C(=O)O",
        "C[C@H](N)C(=O)O",
        "OC(=O)[C@@H](N)C",
    ]
    graphs = [gatv2_graph_from_smiles(smiles) for smiles in equivalent]
    assert len({graph.canonical_smiles for graph in graphs}) == 1
    for graph in graphs[1:]:
        assert torch.equal(graph.x, graphs[0].x)
        assert torch.equal(graph.edge_index, graphs[0].edge_index)
        assert torch.equal(graph.edge_attr, graphs[0].edge_attr)
        assert torch.equal(graph.atom_atomic_numbers, graphs[0].atom_atomic_numbers)
        assert torch.equal(graph.atom_symmetry_class, graphs[0].atom_symmetry_class)


def test_enantiomers_remain_distinguishable_after_canonicalization():
    first = gatv2_graph_from_smiles("N[C@@H](C)C(=O)O")
    second = gatv2_graph_from_smiles("N[C@H](C)C(=O)O")
    assert first.canonical_smiles != second.canonical_smiles
    assert not torch.equal(first.x[:, 41:44], second.x[:, 41:44])
    assert torch.equal(first.atom_atomic_numbers, second.atom_atomic_numbers)


def test_unspecified_stereochemistry_has_distinct_explicit_category():
    unspecified = gatv2_graph_from_smiles("NC(C)C(=O)O")
    specified = gatv2_graph_from_smiles("N[C@@H](C)C(=O)O")
    def alpha_carbon(graph):
        is_carbon = graph.atom_atomic_numbers == 6
        degree_three = graph.x[:, 15] == 1
        one_hydrogen = graph.x[:, 30] == 1
        return torch.where(is_carbon & degree_three & one_hydrogen)[0]

    unspecified_center = alpha_carbon(unspecified)
    specified_center = alpha_carbon(specified)
    assert unspecified_center.numel() == 1
    assert specified_center.numel() == 1
    assert unspecified.x[unspecified_center[0], 41:44].tolist() == [1.0, 0.0, 0.0]
    assert specified.x[specified_center[0], 41:44].tolist() in (
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    )


def test_canonical_to_input_atom_mapping_is_stereochemical_and_structural():
    smiles = "OCC"
    original = parse_smiles(smiles)
    graph = gatv2_graph_from_smiles(smiles)
    mapping = graph.canonical_to_input_atom.tolist()
    canonical = parse_smiles(graph.canonical_smiles)
    assert sorted(mapping) == list(range(original.GetNumAtoms()))
    for canonical_idx, input_idx in enumerate(mapping):
        assert canonical.GetAtomWithIdx(canonical_idx).GetAtomicNum() == original.GetAtomWithIdx(
            input_idx
        ).GetAtomicNum()
    for bond in canonical.GetBonds():
        input_bond = original.GetBondBetweenAtoms(
            mapping[bond.GetBeginAtomIdx()], mapping[bond.GetEndAtomIdx()]
        )
        assert input_bond is not None
        assert input_bond.GetBondType() == bond.GetBondType()


def test_symmetric_atoms_have_explicit_equivalence_classes_and_valid_mapping():
    graph = gatv2_graph_from_smiles("c1ccccc1")
    assert sorted(graph.canonical_to_input_atom.tolist()) == list(range(6))
    assert len(set(graph.atom_symmetry_class.tolist())) == 1


@pytest.mark.parametrize(
    ("smiles", "bond_type_position"),
    [("C=C", 1), ("C#N", 2), ("F/C=C/F", 1)],
)
def test_double_triple_and_stereospecific_bonds(smiles, bond_type_position):
    graph = gatv2_graph_from_smiles(smiles)
    double_or_triple = graph.edge_attr[:, bond_type_position] == 1
    assert double_or_triple.sum().item() == 2
    assert torch.all(graph.edge_attr[double_or_triple, bond_type_position] == 1)
    assert graph.edge_index.shape[1] == 2 * parse_smiles(smiles).GetNumBonds()
    assert graph.edge_attr.shape == (graph.edge_index.shape[1], 14)


@pytest.mark.parametrize(
    ("smiles", "stereo_column"),
    [("F/C=C/F", 8), ("F/C=C\\F", 7)],
)
def test_e_and_z_have_distinct_expected_stereo_categories(smiles, stereo_column):
    graph = gatv2_graph_from_smiles(smiles)
    double_edges = graph.edge_attr[:, 1] == 1
    assert double_edges.sum().item() == 2
    assert torch.all(graph.edge_attr[double_edges, 5:12].sum(dim=1) == 1)
    assert torch.all(graph.edge_attr[double_edges, stereo_column] == 1)
    other_stereo_columns = [column for column in range(5, 12) if column != stereo_column]
    assert torch.all(graph.edge_attr[double_edges][:, other_stereo_columns] == 0)


@pytest.mark.parametrize(
    ("stereo", "stereo_column"),
    [
        (Chem.BondStereo.STEREOCIS, 9),
        (Chem.BondStereo.STEREOTRANS, 10),
    ],
)
def test_legacy_cis_trans_categories_are_encoded(stereo, stereo_column):
    molecule = parse_smiles("FC=CF")
    bond = molecule.GetBondWithIdx(1)
    bond.SetStereoAtoms(0, 3)
    bond.SetStereo(stereo)
    features = gatv2_bond_features(bond)
    assert features[stereo_column] == 1
    assert sum(features[5:12]) == 1


def test_double_bond_stereo_feature_is_copied_to_reverse_edge():
    graph = gatv2_graph_from_smiles("F/C=C/F")
    assert torch.any(graph.edge_attr[:, 7:12].sum(dim=1) > 0)
    for edge_col in range(0, graph.edge_index.shape[1], 2):
        assert torch.equal(graph.edge_index[:, edge_col], graph.edge_index[:, edge_col + 1].flip(0))
        assert torch.equal(graph.edge_attr[edge_col], graph.edge_attr[edge_col + 1])


def test_disconnected_molecule_keeps_components_and_isolated_atom():
    graph = gatv2_graph_from_smiles("CC.O")
    assert graph.num_nodes == 3
    assert graph.edge_index.shape == (2, 2)
    assert graph.atom_atomic_numbers.tolist() == [6, 6, 8]
    assert 2 not in graph.edge_index


def test_graphdta_zero_edge_graph_has_correct_shape_and_num_nodes():
    graph = graphdta_graph_from_smiles("C", molecule_id="isolated")
    assert graph.num_nodes == 1
    assert graph.x.shape == (1, 78)
    assert graph.edge_index.dtype == torch.int64
    assert graph.edge_index.shape == (2, 0)


def test_directed_edge_index_and_attributes_align_for_each_bond():
    graph = gatv2_graph_from_smiles("CCO")
    assert graph.edge_index.shape == (2, 4)
    assert graph.edge_attr.shape == (4, 14)
    for edge_col in range(0, graph.edge_index.shape[1], 2):
        left, right = graph.edge_index[:, edge_col].tolist()
        reverse = graph.edge_index[:, edge_col + 1].tolist()
        assert reverse == [right, left]
        assert torch.equal(graph.edge_attr[edge_col], graph.edge_attr[edge_col + 1])


def test_atom_order_metadata_tracks_input_order_not_canonical_order():
    graph = gatv2_graph_from_smiles("OCC", molecule_id="ordered")
    assert graph.atom_order.tolist() == [0, 1, 2]
    assert graph.atom_atomic_numbers.tolist() == [6, 6, 8]
    assert graph.canonical_to_input_atom.tolist() == [2, 1, 0]
    assert graph.molecule_id == "ordered"
    assert graph.smiles == "OCC"


def test_graphdta_canonical_atom_map_recovers_input_indices():
    graph = graphdta_graph_from_smiles("OCC")
    assert graph.canonical_smiles == "CCO"
    assert graph.canonical_to_input_atom.tolist() == [2, 1, 0]
    for canonical_idx, source_idx in enumerate(graph.canonical_to_input_atom.tolist()):
        assert graph.atom_atomic_numbers[canonical_idx] == Chem.MolFromSmiles("OCC").GetAtomWithIdx(
            source_idx
        ).GetAtomicNum()


@pytest.mark.parametrize("builder", [graphdta_graph_from_smiles, gatv2_graph_from_smiles])
def test_graph_batching_offsets_edges_and_preserves_local_atom_order(builder):
    first = builder("CCO", molecule_id="ethanol")
    second = builder("C=C", molecule_id="ethene")
    batch = batch_molecular_graphs([first, second])
    assert batch.num_graphs == 2
    assert batch.ptr.tolist() == [0, 3, 5]
    assert batch.batch.tolist() == [0, 0, 0, 1, 1]
    assert batch.atom_order.tolist() == [0, 1, 2, 0, 1]
    assert batch.molecule_id == ["ethanol", "ethene"]
    restored = batch.to_data_list()
    assert restored[1].atom_order.tolist() == [0, 1]
    assert restored[1].molecule_id == "ethene"
    expected_edges = torch.cat(
        [first.edge_index, second.edge_index + first.num_nodes], dim=1
    )
    assert torch.equal(batch.edge_index, expected_edges)
    if builder is gatv2_graph_from_smiles:
        assert batch.edge_attr.shape == (6, GATV2_BOND_FEATURE_DIM)
        assert torch.equal(batch.edge_attr, torch.cat([first.edge_attr, second.edge_attr]))
        assert batch.edge_index[:, -2:].tolist() == [[3, 4], [4, 3]]
        assert torch.equal(
            batch.canonical_to_input_atom,
            torch.cat([first.canonical_to_input_atom, second.canonical_to_input_atom]),
        )
    else:
        assert "edge_attr" not in batch
    assert restored[0].smiles == "CCO"
    assert restored[1].smiles == "C=C"
    assert restored[0].canonical_smiles == first.canonical_smiles


@pytest.mark.parametrize("builder", [graphdta_graph_from_smiles, gatv2_graph_from_smiles])
def test_batch_of_only_zero_edge_graphs(builder):
    batch = batch_molecular_graphs(
        [builder("C", molecule_id="carbon"), builder("[NH4+]", molecule_id="ammonium")]
    )
    assert batch.ptr.tolist() == [0, 1, 2]
    assert batch.batch.tolist() == [0, 1]
    assert batch.edge_index.shape == (2, 0)
    assert batch.molecule_id == ["carbon", "ammonium"]
    if builder is gatv2_graph_from_smiles:
        assert batch.edge_attr.shape == (0, GATV2_BOND_FEATURE_DIM)


def test_batch_rejects_mixed_feature_schemas_and_empty_input():
    with pytest.raises(ValueError, match="At least one"):
        batch_molecular_graphs([])
    with pytest.raises(ValueError, match="mixed"):
        batch_molecular_graphs(
            [graphdta_graph_from_smiles("CC"), gatv2_graph_from_smiles("CC")]
        )


def test_cpu_gatv2_forward_accepts_proposed_graph_batch():
    batch = batch_molecular_graphs(
        [gatv2_graph_from_smiles("CCO"), gatv2_graph_from_smiles("c1ccccc1")]
    )
    layer = GATv2Conv(44, 8, heads=2, edge_dim=14)
    output = layer(batch.x, batch.edge_index, batch.edge_attr)
    assert output.shape == (batch.num_nodes, 16)
    assert torch.isfinite(output).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_gatv2_forward_accepts_proposed_graph_batch():
    batch = batch_molecular_graphs(
        [gatv2_graph_from_smiles("CCO"), gatv2_graph_from_smiles("C")]
    ).to("cuda")
    layer = GATv2Conv(44, 8, heads=2, edge_dim=14).cuda()
    output = layer(batch.x, batch.edge_index, batch.edge_attr)
    assert output.is_cuda
    assert output.shape == (batch.num_nodes, 16)
    assert torch.isfinite(output).all()
