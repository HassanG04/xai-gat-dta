# Molecular Graph Feature Contracts

This document defines two separate, versioned RDKit-to-PyG representations. The builders retain the exact caller-provided string as the original input SMILES, parse it with RDKit sanitization, generate canonical isomeric SMILES, and reparse that canonical string. Node rows and bond endpoints follow the reparsed canonical molecule's RDKit atom order. Both return `canonical_to_input_atom`, where element `c` is the original-input RDKit atom index corresponding to canonical graph node row `c`. This matches GraphDTA's upstream ligand canonicalization and makes proposed local chirality tags deterministic for equivalent SMILES under the pinned RDKit version. Do not substitute one feature schema for the other in an experiment.

## Shared parsing and graph rules

`xai_gat_dta.features.molecular.parse_smiles` accepts a non-empty string without surrounding whitespace. `None`, non-string inputs, empty/whitespace-only strings, surrounding whitespace, invalid SMILES, sanitization failures, and zero-atom results raise informative exceptions. The parser does not strip or repair input and does not add explicit hydrogens. RDKit’s SMILES atom order is retained. Disconnected components remain disconnected.

Every chemical bond produces two directed entries in `edge_index`, one for each direction. The proposed representation duplicates the same bond feature row for both directed edges. No chemical self-loops are generated. A valid isolated atom has `num_nodes=1`, `edge_index` with shape `[2, 0]`, and, for GATv2, `edge_attr` with shape `[0, 14]`.

Both graph builders return `torch_geometric.data.Data`. `smiles` stores the exact original input text; `canonical_smiles` stores the canonical isomeric string used to create the graph; `atom_order` is `0..N-1` in canonical graph row order; `canonical_to_input_atom` maps each canonical graph row back to the atom index in `Chem.MolFromSmiles(original_smiles)`. `atom_atomic_numbers` and `atom_symmetry_class` are row-aligned with canonical graph order. Mapping/class tensor names intentionally avoid `index`, so PyG batching concatenates them without node offsets. PyG offsets `edge_index` normally. `batch_molecular_graphs` rejects empty batches, mixed schemas, and malformed graph tensors.

Both builders find a chirality-aware graph isomorphism from the canonical molecule to the original parsed molecule; construction fails if this is not a complete bijection. For example, input `OCC` remains in `Data.smiles`, `Data.canonical_smiles` is `CCO`, graph node rows use the canonical molecule's C-C-O order, and `canonical_to_input_atom` maps those rows to the input O-C-C atom indices. Symmetric atoms can have multiple valid mappings. The stored mapping is one valid RDKit match, and `atom_symmetry_class` marks equivalent atoms for grouped attribution/rendering. Individual attribution assignments within a symmetric class are not uniquely determined by the molecule; report those atoms as an equivalence class where needed.

The 44D category schema remains unchanged: its chirality group is RDKit local CW/CCW plus unspecified. Canonical isomeric preprocessing makes that local convention deterministic for equivalent SMILES under the pinned RDKit behavior. Enantiomers remain distinct; omitted stereochemistry remains explicitly unspecified.

## GraphDTA-compatible schema: `graphdta-atom78-v1`

The 78 dimensions follow the pinned GraphDTA `create_data.py::atom_features` contract. Each categorical group is one-hot, then the full vector is divided by its own sum, exactly as the original implementation does. Since aromaticity is a single 0/1 flag, aromatic atoms have five active entries before normalization and nonaromatic atoms have four. Do not replace this with division by the number of groups or use the proposed schema’s unnormalized features.

| Group | Dimensions | Category ordering / behavior |
|---|---:|---|
| Atom symbol | 44 | `C, N, O, S, F, Si, P, Cl, Br, Mg, Na, Ca, Fe, As, Al, I, B, V, K, Tl, Yb, Sb, Sn, Ag, Pd, Co, Se, Ti, Zn, H, Li, Ge, Cu, Au, Ni, Cd, In, Mn, Zr, Cr, Pt, Hg, Pb, Unknown`. Unknown symbols map to `Unknown`. |
| Degree | 11 | Integer values `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10`. Values outside this list raise; they are not mapped to an unknown category. |
| Total hydrogen count | 11 | Integer values `0` through `10`; out-of-range values map to category `10`, matching GraphDTA’s `one_of_k_encoding_unk`. |
| Implicit valence | 11 | Integer values `0` through `10`; out-of-range values map to category `10`, matching GraphDTA. The implementation deliberately uses RDKit’s `GetImplicitValence()` API for feature compatibility. |
| Aromaticity | 1 | `0` or `1`. |
| **Total** | **78** | Per-atom vector divided by its sum. |

This path has no `edge_attr`. It does not call `Chem.AddHs`; this matches GraphDTA’s ordinary heavy-atom SMILES graph construction. Explicit hydrogen atoms present in an input SMILES are not manually removed; RDKit parsing semantics are retained. The graph atom order and bond endpoints follow the RDKit molecule reparsed from `canonical_smiles`, as in GraphDTA's upstream conversion. Edges are built directly from those RDKit bonds in both directions; edge ordering may differ from NetworkX’s iteration order, but graph connectivity and features are equivalent. Use `canonical_to_input_atom` to map atom scores back to the original caller order.

## Proposed GATv2 schema: `gatv2-atom44-bond14-v1`

The inspected audit and design documentation described feature families but did not define a complete 44D/14D category contract. This is therefore a new versioned proposal. Categorical groups are one-hot; binary groups use `0.0`/`1.0`. Features are not GraphDTA-normalized.

### Atom features

| Group | Dimensions | Category ordering / behavior |
|---|---:|---|
| Element | 12 | `C, N, O, S, P, F, Cl, Br, I, B, Si, other`. Unlisted elements map to `other`. |
| Degree | 6 | `0, 1, 2, 3, 4, 5+`. Values above 4 map to `5+`. |
| Formal charge | 5 | `<=−2, −1, 0, +1, >=+2`. Values at either extreme map to the corresponding bucket. |
| Hybridization | 6 | RDKit `SP, SP2, SP3, SP3D, SP3D2, other/unspecified`. Unlisted/unspecified RDKit tags map to the final category. |
| Total hydrogen count | 5 | `0, 1, 2, 3, 4+`. Values above 3 map to `4+`. |
| Total valence | 5 | `0, 1, 2, 3, 4+`. Values above 3 map to `4+`. |
| Aromaticity | 1 | `0` or `1`. |
| Ring membership | 1 | `0` or `1`. |
| Chirality | 3 | RDKit `CHI_UNSPECIFIED, CHI_TETRAHEDRAL_CW, CHI_TETRAHEDRAL_CCW`. Other tags map to `CHI_UNSPECIFIED`. |
| **Total** | **44** | One-hot categorical groups and binary flags; no GraphDTA normalization. |

### Bond features

| Group | Dimensions | Category ordering / behavior |
|---|---:|---|
| Bond type | 5 | RDKit `SINGLE, DOUBLE, TRIPLE, AROMATIC, other`. Other types map to `other`. |
| Bond stereochemistry | 7 | RDKit `STEREONONE, STEREOANY, STEREOZ, STEREOE, STEREOCIS, STEREOTRANS, other/unspecified`. Other values map to the final category. |
| Conjugation | 1 | `0` or `1`. |
| Ring membership | 1 | `0` or `1`. |
| **Total** | **14** | One-hot categorical groups and binary flags. |

## PyG tensor contract and batching

| Attribute | GraphDTA | Proposed GATv2 |
|---|---|---|
| `x` | `float32 [N, 78]` | `float32 [N, 44]` |
| `edge_index` | `int64 [2, E]` | `int64 [2, E]` |
| `edge_attr` | absent | `float32 [E, 14]` |
| `num_nodes` | explicitly set to `N` | explicitly set to `N` |
| `atom_order` | local `int64 [N]` | local `int64 [N]` |
| `atom_atomic_numbers` | local `int64 [N]` | local `int64 [N]` |
| `canonical_to_input_atom` | canonical-to-input bijection `int64 [N]` | canonical node row to source-SMILES RDKit atom `int64 [N]` |
| `atom_symmetry_class` | `int64 [N]` | `int64 [N]` |

`Batch.from_data_list` concatenates node features and atom metadata, offsets `edge_index`, creates `batch` node-to-graph assignments, and records graph boundaries in `ptr`. `atom_order` and `canonical_to_input_atom` remain molecule-local after batching. For batched node row `r`, graph ID is `batch[r]`; recover source input atom as `canonical_to_input_atom[r]` within that molecule. Graph-level strings are recoverable in graph order through `to_data_list()`.

## Validation, failure policy, and limitations

- Invalid input is an error, not a dropped benchmark row. A future dataset integration must surface the drug ID and follow the dataset protocol rather than silently shrinking a split.
- RDKit sanitization handles ordinary aromaticity and valence checks. This code does not neutralize charges, strip salts, standardize tautomers, or repair structures.
- Feature categories compress uncommon chemistry into `other` or the stated overflow bins. Those categories should be reviewed if benchmark chemistry includes meaningful elements or valence patterns outside the specified buckets.
- Atom chirality uses RDKit chiral tags, which are local CW/CCW encodings, not direct CIP R/S labels. Visualization should retain the original molecule and not label these features as R/S.
- Bond stereochemistry depends on stereochemical information present in the source SMILES; absent stereo remains `STEREONONE`.
- The proposed 44D/14D representation is an input feature contract only. It does not establish model performance, chemical validity of every possible feature perturbation, or attribution faithfulness.
- The GraphDTA schema preserves the original degree failure behavior. High-degree atoms outside 0–10 are rejected, and unusual element, hydrogen, or valence values follow the pinned unknown-bucket behavior.

## AI dependency installation

The CPU/data requirements remain in `requirements.txt`; `requirements-ai.txt` adds the tested PyTorch 2.11/PyG 2.8 model stack. The CUDA wheel source is isolated in `requirements-gpu-cu128.txt`. On Windows PowerShell, install the CUDA 12.8 build and AI requirements with:

```powershell
python -m pip install -r requirements-gpu-cu128.txt
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip check
```

This stack was observed in the project environment as Python 3.14.11, PyTorch 2.11.0+cu128, PyG 2.8.0, RDKit 2026.9.3, NumPy 2.5.5, and setuptools 78.1.0. The development pin uses setuptools 78.1.0 to satisfy PyTorch’s `<82` runtime bound. `pyproject.toml` retains setuptools 84.2.1 for its isolated PEP 517 build environment; keep build isolation enabled when installing the project.
