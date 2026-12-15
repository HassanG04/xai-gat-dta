# Data governance and provenance

## Scope of this run

An earlier private P1 run used the authors' reproduction instructions. Its aggregate reports are preserved. A later email approval permits the project to use DAVIS and KIBA only while this repository is private; the project owner separately confirmed local training, development validation, fixed-test evaluation, and aggregate-result upload to this private repository. This scoped permission does not assign an upstream license to either derived bundle and grants no public redistribution, public checkpoint, cloud-upload, or external-publication rights. Every benchmark access now checks the authorization record and verifies repository visibility using the authenticated GitHub CLI.

## Approval record

- **Approver:** Hassan Gebril.
- **Approval date:** 2026-12-14.
- **Email subject:** “Request of paper data”.
- **Approval statement supplied by the project owner:** “Your request was approved. You can work on the data ONLY if the repository is private.”
- **Evidence handling:** The email details and quoted statement were supplied by the project owner. The original correspondence is retained outside Git and is not committed.
- **Condition:** `HassanG04/xai-gat-dta` must be confirmed private immediately before every benchmark access. The Python authorization guard and PowerShell experiment runner both call `gh repo view HassanG04/xai-gat-dta --json nameWithOwner,isPrivate,url` and fail closed unless the returned repository identity matches and `isPrivate` is true.
- **Project-owner scope attestation:** DAVIS and KIBA; local training; local development validation; fixed-test evaluation; and upload of aggregate experimental metrics, plots, and reports to the private repository.
- **Restrictions:** No public dataset redistribution, public model-weight/checkpoint distribution, cloud upload, or publication outside the private repository. Raw and processed benchmark data, embedding caches, and checkpoints remain local and Git-ignored.
- **Exact project bundle pins:** DeepDTA `a546a8433a6822e958f36171c4356ad6f414d623`; GraphDTA `6162245c6776684b391d30610850fe7077478435`. These are the repository's pinned DAVIS/KIBA benchmark bundle revisions. The approval applies to the project datasets; it does not change upstream source licenses or grant broader rights.

The configuration records `research_use_status: verified` for private-repository use only. The separate `derived_bundle_license` fields remain `unresolved`. The authorization guard checks both the recorded scope and live private visibility before reads; the private-repository condition is not a one-time approval.

| Material | Evidence checked on 2026-12-11 | Disposition |
|---|---|---|
| DAVIS measurements | The original Nature page links Supplementary Table 4 with binding results for 72 inhibitors and 442 kinase assays. The original data page requests citation to Davis et al. and provides the affinity file. Neither page states a dataset license. | Scoped private-repository use is authorized by the approval record above. No public data license or redistribution right is inferred. |
| KIBA observations | The author deposit [Zenodo record 5105698](https://zenodo.org/records/5105698) identifies the KIBA dataset, provides `kiba.zip`, and states Creative Commons Attribution 4.0 International under Rights. | Scoped private-repository use is authorized by the approval record above. CC BY 4.0 remains attached to the upstream Zenodo deposit; the derived bundle license chain remains unresolved and no public redistribution right is inferred. |
| DeepDTA benchmark | The [pinned author data README](https://github.com/hkmztrk/DeepDTA/blob/a546a8433a6822e958f36171c4356ad6f414d623/data/README.md) documents the affinity scales and fold use. The pinned repository tree has no license file. | Reproduction instructions are verified. They do not grant a license for the five-file bundle. |
| GraphDTA copy | The [pinned author README](https://github.com/thinng/GraphDTA/blob/6162245c6776684b391d30610850fe7077478435/README.md) says its files were downloaded from DeepDTA and gives the same data paths. The pinned repository tree has no license file. | Independent equality evidence is verified. It does not add reuse terms for the copied benchmark files. |

## Rights determination recorded on 2026-12-11

The evidence supports two separate conclusions. KIBA's original Zenodo deposit is openly licensed under CC BY 4.0. That license is attached to the deposit identified by DOI 10.5281/zenodo.5105698. The local benchmark inputs are five files copied from pinned GitHub revisions and represent a filtered and split benchmark derived from the broader deposit. No source page located during this review assigns CC BY 4.0 to that exact GitHub bundle. DAVIS has an authoritative original publication and supplementary data page, but those pages provide no explicit dataset license. A later paper's statement about a DAVIS license is not a rights grant from the original data owner and is not used to change the status here.

The project records upstream source terms separately from the scoped private-use permission. The permission supports only the project uses listed in the approval record and depends on this repository staying private. It does not resolve the general license status of the processed packages.

## Provenance chain

`configs/benchmarks.json` records both commit/tree IDs, expected sizes and each source's Git blob ID. The GitHub Git Trees API at the two pinned trees independently returned identical blob IDs and sizes for each corresponding input. SHA-256 was then calculated independently on both official revision ZIPs and pinned. Acquisition accepts only the ten listed paths per repository. It verifies byte size, Git blob SHA-1 (including the Git header) and SHA-256 before publishing a local snapshot. Every audit rechecks the pins. Use the four manifests under `reports/data/` for file URLs, transport source, DOIs and UTC acquisition timestamps. For ZIP acquisition the recorded timestamp is the observed download file modification time; direct HTTPS runs record the retrieval time. No wall-clock dates are baked into the dataset hash.

The legacy Y files use pickle protocol 2 and contiguous little-endian float64 buffers. The importer parses opcodes as inert data and recognizes the inspected ndarray layout. It never invokes pickle deserialization, Python reducers or constructors from the file. The local derived matrix is a numeric NPY file. Load it with `allow_pickle=False`.

All input content remains local. Only source pins, acquisition metadata, counts, split digests and aggregate EDA are eligible for the private code repository. No per-target records, drug identifiers, sequences, SMILES, individual labels, fold index lists, trained weights or credentials were staged.

## Scratch study limits

The private approval applies to the named source revisions only. No permission to download an additional TCBB data bundle, run alternate nested testing or upload private files to hosted notebooks is inferred. The TCBB runner requires a separate review record. Only the synthetic demonstration runs in CI and hosted Colab. The full identity audit may read both partitions. Training verifies the development export against its own SHA-256 and the per-fold label digests without opening the raw matrix or test table. Model inputs use only structures and amino acid sequences.

The original correspondence was outside the checkout. The basis for this revision is the owner's recorded authorization. No general upstream license or redistribution right has been established.
