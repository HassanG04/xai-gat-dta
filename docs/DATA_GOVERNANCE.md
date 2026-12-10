# Data governance and provenance

## Scope of this run

An earlier private P1 run used the authors' reproduction instructions. Its aggregate reports are preserved. The formal research-use determination for both complete processed bundles remains open. All four benchmark commands check this determination before acquiring or decoding records. For each dataset, document the applicable terms or permission for these inputs from both sources, its scope and evidence, before setting `research_use_status` to `verified` and updating `use_evidence` in the configuration. Distribution rights require a separate determination. Keep raw and derived records out of all remotes, including private remotes.

| Material | Evidence checked on 2026-12-10 | Disposition |
|---|---|---|
| DAVIS measurements | Davis et al., DOI 10.1038/nbt.1990, and the processed benchmark data documentation | Original publication and benchmark identity established. No explicit complete-bundle license found. |
| KIBA observations | Tang et al., DOI 10.1021/ci400709d. The author’s deposit at [Zenodo](https://zenodo.org/records/5105698) lists CC BY 4.0 for that deposit. | Attribution applies to the original deposit. The processed benchmark adds selected entities, transformations and folds. Its complete-bundle terms remain unresolved. |
| DeepDTA benchmark | [Pinned author instructions](https://github.com/hkmztrk/DeepDTA/blob/a546a8433a6822e958f36171c4356ad6f414d623/data/README.md) explain how readers use Y and the fold indices. The pinned repository tree contains no license file. | Local reproduction only for this project. No upstream code copied or license assigned. |
| GraphDTA copy | [Pinned author README](https://github.com/thinng/GraphDTA/blob/6162245c6776684b391d30610850fe7077478435/README.md) attributes these files to DeepDTA and provides reproduction commands. No license file found in the pinned tree. | Used for independent equality checks only. |

## Provenance chain

`configs/benchmarks.json` records both commit/tree IDs, expected sizes and each source's Git blob ID. The GitHub Git Trees API at the two pinned trees independently returned identical blob IDs and sizes for each corresponding input. SHA-256 was then calculated independently on both official revision ZIPs and pinned. Acquisition accepts only the ten listed paths per repository. It verifies byte size, Git blob SHA-1 (including the Git header) and SHA-256 before publishing a local snapshot. Every audit rechecks the pins. Use the four manifests under `reports/data/` for file URLs, transport source, DOIs and UTC acquisition timestamps. For ZIP acquisition the recorded timestamp is the observed download file modification time; direct HTTPS runs record the retrieval time. No wall-clock dates are baked into the dataset hash.

The legacy Y files use pickle protocol 2 and contiguous little-endian float64 buffers. The importer parses opcodes as inert data and recognizes the inspected ndarray layout. It never invokes pickle deserialization, Python reducers or constructors from the file. The local derived matrix is a numeric NPY file. Load it with `allow_pickle=False`.

All input content remains local. Only source pins, acquisition metadata, counts, split digests and aggregate EDA are eligible for the private code repository. No per-target records, drug identifiers, sequences, SMILES, individual labels, fold index lists, trained weights or credentials were staged.
