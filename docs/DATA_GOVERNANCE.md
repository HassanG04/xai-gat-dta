# Data governance and provenance

## Scope of this run

An earlier private P1 run used the authors' reproduction instructions. Its aggregate reports are preserved. The source-level rights findings are recorded below, while the formal research-use determination for both complete processed bundles remains open. All four benchmark commands check this determination before acquiring or decoding records. For each dataset, the configuration records the exact source terms, evidence URLs and the separate status of the derived DeepDTA and GraphDTA bundle. Set `research_use_status` to `verified` only after a rights-holder or institutional determination covers the exact inputs. Distribution rights require a separate determination. Keep raw and derived records out of all remotes, including private remotes.

| Material | Evidence checked on 2026-12-10 | Disposition |
|---|---|---|
| DAVIS measurements | The original Nature page links Supplementary Table 4 with binding results for 72 inhibitors and 442 kinase assays. The original data page requests citation to Davis et al. and provides the affinity file. Neither page states a dataset license. | Source identity and access are verified. The exact processed benchmark bundle remains unresolved because no license is stated for the source tables or the DeepDTA/GraphDTA repackaging. |
| KIBA observations | The author deposit [Zenodo record 5105698](https://zenodo.org/records/5105698) identifies the KIBA dataset, provides `kiba.zip`, and states Creative Commons Attribution 4.0 International under Rights. | CC BY 4.0 is verified for the Zenodo deposit. The exact DeepDTA/GraphDTA bundle applies filtering, transformations and split files whose combined terms are not stated, so its status remains unresolved. |
| DeepDTA benchmark | The [pinned author data README](https://github.com/hkmztrk/DeepDTA/blob/a546a8433a6822e958f36171c4356ad6f414d623/data/README.md) documents the affinity scales and fold use. The pinned repository tree has no license file. | Reproduction instructions are verified. They do not grant a license for the five-file bundle. |
| GraphDTA copy | The [pinned author README](https://github.com/thinng/GraphDTA/blob/6162245c6776684b391d30610850fe7077478435/README.md) says its files were downloaded from DeepDTA and gives the same data paths. The pinned repository tree has no license file. | Independent equality evidence is verified. It does not add reuse terms for the copied benchmark files. |

## Rights determination recorded on 2026-12-11

The evidence supports two separate conclusions. KIBA's original Zenodo deposit is openly licensed under CC BY 4.0. That license is attached to the deposit identified by DOI 10.5281/zenodo.5105698. The local benchmark inputs are five files copied from pinned GitHub revisions and represent a filtered and split benchmark derived from the broader deposit. No source page located during this review assigns CC BY 4.0 to that exact GitHub bundle. DAVIS has an authoritative original publication and supplementary data page, but those pages provide no explicit dataset license. A later paper's statement about a DAVIS license is not a rights grant from the original data owner and is not used to change the status here.

The project therefore records source terms precisely and retains the acquisition gate. The remaining blocker is a written determination from the relevant rights holder or the institution's research-governance process covering private local research use of the exact processed files. This is a rights question that cannot be settled by citation, checksum equality or the fact that a file is publicly downloadable.

## Provenance chain

`configs/benchmarks.json` records both commit/tree IDs, expected sizes and each source's Git blob ID. The GitHub Git Trees API at the two pinned trees independently returned identical blob IDs and sizes for each corresponding input. SHA-256 was then calculated independently on both official revision ZIPs and pinned. Acquisition accepts only the ten listed paths per repository. It verifies byte size, Git blob SHA-1 (including the Git header) and SHA-256 before publishing a local snapshot. Every audit rechecks the pins. Use the four manifests under `reports/data/` for file URLs, transport source, DOIs and UTC acquisition timestamps. For ZIP acquisition the recorded timestamp is the observed download file modification time; direct HTTPS runs record the retrieval time. No wall-clock dates are baked into the dataset hash.

The legacy Y files use pickle protocol 2 and contiguous little-endian float64 buffers. The importer parses opcodes as inert data and recognizes the inspected ndarray layout. It never invokes pickle deserialization, Python reducers or constructors from the file. The local derived matrix is a numeric NPY file. Load it with `allow_pickle=False`.

All input content remains local. Only source pins, acquisition metadata, counts, split digests and aggregate EDA are eligible for the private code repository. No per-target records, drug identifiers, sequences, SMILES, individual labels, fold index lists, trained weights or credentials were staged.
