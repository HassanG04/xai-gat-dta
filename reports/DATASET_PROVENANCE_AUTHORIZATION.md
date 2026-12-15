# DAVIS and KIBA Dataset Provenance and Authorization Audit

## Authorization addendum — 2026-12-14

This addendum supersedes the earlier unresolved **intended-use decisions** below. The upstream license and provenance observations remain unchanged.

- The project owner supplied an email approval from **Hassan Gebril**, dated **2026-12-14**, subject **“Request of paper data”**, with the statement: “Your request was approved. You can work on the data ONLY if the repository is private.” The original correspondence remains outside Git; the quoted details are recorded as provided and were not independently inspected.
- The project owner attested that permission covers DAVIS and KIBA, private local training, local development validation, fixed-test evaluation, and uploading aggregate experimental metrics, plots, and reports to the private repository.
- The scope excludes public dataset redistribution, public model-weight/checkpoint distribution, cloud upload, and publication outside the private repository. Raw/processed benchmark data, embeddings/caches, and checkpoints remain local.
- Exact project pins remain DeepDTA `a546a8433a6822e958f36171c4356ad6f414d623` and GraphDTA `6162245c6776684b391d30610850fe7077478435`. This private-use permission does not grant a general upstream license; derived bundle-license fields remain unresolved.
- `configs/benchmarks.json` records both research-use statuses as verified for the restricted scope. Python and PowerShell access paths require a fresh authenticated `gh repo view HassanG04/xai-gat-dta --json nameWithOwner,isPrivate,url` check and fail closed unless the repository identity matches and `isPrivate` is true.

No training or benchmark-level verification is claimed by this addendum. Dataset checksums and split integrity must still be run from the owner's authenticated Windows PowerShell session.

**Audit date:** 2026-12-11
**Repository branch:** `feature/mahmoud-ai`
**Scope:** Source, version, and rights review for the benchmark inputs specified by this repository. This was a documentation/configuration audit only. No benchmark records were opened, loaded, sampled, or analyzed; no model training was run; and `configs/benchmarks.json` and the use gate were not changed.

## Authorization summary

> **Current status:** Private project use is authorized under the 2026-12-14 approval record above, subject to live private-repository verification. The unresolved entries in this original audit describe the status as of 2026-12-11 and are superseded for the specifically approved operations. Underlying upstream/derived bundle license findings remain unchanged.

| Dataset | Exact local benchmark source | Upstream licensing evidence | Intended-use decision |
|---|---|---|---|
| DAVIS | Five-file DeepDTA bundle at `a546a8433a6822e958f36171c4356ad6f414d623`; GraphDTA copy at `6162245c6776684b391d30610850fe7077478435` has matching file digests | Original article/provider pages identify the data and request citation, but do not state a general dataset license. | **AUTHORIZED** for the private project operations in the addendum; public redistribution remains unauthorized. |
| KIBA | Five-file DeepDTA bundle at `a546a8433a6822e958f36171c4356ad6f414d623`; GraphDTA copy at `6162245c6776684b391d30610850fe7077478435` has matching file digests | Zenodo record 5105698 licenses its deposit CC BY 4.0. The derived bundle's package-level license terms remain unstated. | **AUTHORIZED** for the private project operations in the addendum; public redistribution remains unauthorized. |

The original audit recorded both exact bundles as unresolved on 2026-12-11. The later approval and owner attestation are recorded in the addendum; the current config marks project use verified only under a mandatory private-repository check. Do not bypass the gate.

## 1. Audit method and repository evidence

I read `configs/benchmarks.json`, `data/README.md`, `data/data/README.md`, `docs/DATA_GOVERNANCE.md`, `docs/REFERENCES.md`, `docs/EXPERIMENT_PROTOCOL.md`, `docs/AI_IMPLEMENTATION.md`, `reports/AI_IMPLEMENTATION_REPORT.md`, the historical `reports/AI_ENGINEER_AUDIT.md`, the four source manifests in `reports/data/`, and the aggregate audit summaries `reports/data/davis_audit.json` and `reports/data/kiba_audit.json`. I inspected the authorization guard implementation, which checks `research_use_status == "verified"` and nonempty use evidence before benchmark access (`src/xai_gat_dta/data/authorization.py::require_benchmark_authorization`).

I did not inspect the contents of the local raw/processed data files or read any sample-level benchmark rows. File identities below come from configuration and source manifests, not a fresh hash computation in this audit.

The recorded provenance chain is:

1. **DeepDTA** (`hkmztrk/DeepDTA`, commit `a546a8433a6822e958f36171c4356ad6f414d623`, tree `5925ed405be2a680971045d86fb7e5bb41d79b2b`). Its pinned data README points to the DAVIS source page and KIBA source/paper, explains the label formats, and says NaN entries mean no experimental value. It describes five development folds and one fixed test fold.
2. **GraphDTA** (`thinng/GraphDTA`, commit `6162245c6776684b391d30610850fe7077478435`, tree `19f9a520f8250bebf6b6c06c4bf4e5766ad65235`). Its README says the DAVIS and KIBA data files were downloaded from DeepDTA. The aggregate local audit summaries record identical SHA-256 values for the five corresponding files in each dataset and `exact_cross_source_match: true`.
3. The pinned source manifests under `reports/data/` record per-file upstream raw URL, archive transport URL, byte size, SHA-256, Git blob ID, revision, and acquisition timestamp. The files are `Y`, `ligands_can.txt`, `proteins.txt`, `folds/train_fold_setting1.txt`, and `folds/test_fold_setting1.txt` for each dataset. The manifest license fields are `unresolved` for the DeepDTA/GraphDTA bundles.

**No Kaggle mirror is the source recorded by this repository.** The manifests identify pinned GitHub repositories and revisions. Kaggle availability or a Kaggle uploader's license cannot be substituted for the source and terms of the bytes pinned here. If a Kaggle copy is ever proposed, its dataset page, uploader rights, applicable platform terms, exact version, and file identity must be audited separately.

The local benchmark release has no independent version identifier in these sources. For reproducibility, identify it by the two pinned repository commits/trees, the per-file hashes in the manifests, and the benchmark schema/split convention. Do not call it a versioned official DAVIS or KIBA release.

## 2. DAVIS provenance and usage

### Original study and source

Davis et al. report kinase-inhibitor selectivity measurements for 72 inhibitors across 442 kinase assays. The Nature article's Supplementary Table 4 is described as binding results in Kd (nM), with blank cells for weak or undetected binding; it is an original assay source, not the same thing as the later DTA benchmark table. The University of Turku-hosted drug-target data page exposes a DAVIS affinity file and asks users who publish results to cite both Pahikkala et al. (the data page's experiment/reuse paper) and the original Davis et al. study.

The repository does **not** pin the Nature XLS supplementary file or the Turku text file as its direct byte source. It pins the commonly used five-file benchmark package from DeepDTA and a bit-identical GraphDTA copy. The project's expected benchmark is 68 drugs × 442 targets with 30,056 observed entries (`configs/benchmarks.json` and `reports/data/davis_audit.json`). The difference from the original 72-inhibitor assay description is evidence that this is a benchmark-derived representation/subset; this report does not infer how particular compounds were selected because no records were inspected.

Pinned sources and project citations:

- DeepDTA DAVIS data directory at the pinned commit: [data/davis](https://github.com/hkmztrk/DeepDTA/tree/a546a8433a6822e958f36171c4356ad6f414d623/data/davis); its [data README](https://github.com/hkmztrk/DeepDTA/blob/a546a8433a6822e958f36171c4356ad6f414d623/data/README.md) describes Kd in nM, the affinity transformation, NaN semantics, and fold indexing.
- GraphDTA pinned README: [README.md](https://github.com/thinng/GraphDTA/blob/6162245c6776684b391d30610850fe7077478435/README.md), which says these dataset files came from DeepDTA.
- Original paper: Davis, M. I. et al. (2011), “Comprehensive analysis of kinase inhibitor selectivity,” *Nature Biotechnology* 29, 1046–1051, [doi:10.1038/nbt.1990](https://doi.org/10.1038/nbt.1990). The publisher page lists Supplementary Table 4 and its contents.
- Original-data provider page: [University of Turku drug-target affinity data](https://staff.cs.utu.fi/~aatapa/data/DrugTarget/), which identifies the Davis affinity file and asks for citations to Pahikkala et al. and Davis et al.
- Benchmark methodology citations: [DeepDTA](https://doi.org/10.1093/bioinformatics/bty593) and [GraphDTA](https://doi.org/10.1093/bioinformatics/btaa921).

### License, terms, and decision

The reviewed Nature supplementary-data description and the Turku provider page provide access and citation instructions, but neither reviewed page states a dataset-specific open license or an explicit grant covering reuse of the exact DeepDTA five-file package. The pinned DeepDTA/GraphDTA benchmark bundle is recorded as license-unresolved in `configs/benchmarks.json` and all four local manifests. Existing governance documentation reports no data license file in the pinned repository trees. A citation request is not itself a license grant; public accessibility is not treated as permission.

**Academic/research training:** The 2026-12-14 email approval and project-owner attestation authorize the scoped private-repository use described in the addendum. This does not change the fact that the reviewed source pages do not state a general license for the exact DAVIS bundle.

**Attribution:** At minimum cite Davis et al. (2011), Pahikkala et al. (2015, DOI [10.1093/bib/bbu010](https://doi.org/10.1093/bib/bbu010), as requested by the Turku source page), and the benchmark package papers DeepDTA and GraphDTA when describing their split/processing. Citation does not cure the missing license.

**Redistribution and trained weights:** No data redistribution grant was established for the exact package. No evidence reviewed assigns a license to weights trained on it or authorizes sharing those weights. Keep data, predictions that may reproduce data, and checkpoints private until the rights determination expressly covers the intended release. This is a conservative project governance action, not a legal conclusion that every trained model necessarily contains protected material.

## 3. KIBA provenance and usage

### Original study and source

Tang et al. introduced KIBA as an integration approach for kinase bioactivity types including IC50, Ki, and Kd, and made a large integrated drug-target activity dataset available. The original paper is “Making sense of large-scale kinase inhibitor bioactivity data sets: a comparative and integrative analysis,” *Journal of Chemical Information and Modeling* 54(3), 735–743 (2014), [doi:10.1021/ci400709d](https://doi.org/10.1021/ci400709d). The corresponding author deposit is [Zenodo record 5105698](https://zenodo.org/records/5105698), DOI [10.5281/zenodo.5105698](https://doi.org/10.5281/zenodo.5105698). Zenodo identifies the dataset, provides `kiba.zip`, requests citation to the PubMed article and ACS paper, and explicitly lists **Creative Commons Attribution 4.0 International** in its Rights section.

The repository's local KIBA benchmark is not the full Zenodo deposit. It is the five-file DeepDTA benchmark package, with a GraphDTA copy that the recorded audit says is byte-identical. Project configuration identifies 2,111 drugs × 229 targets and 118,254 observed benchmark interactions. DeepDTA's data README distinguishes original and transformed KIBA values and says the article used the transformed form. This audit does not inspect the numerical values or reconstruct the transformations.

Pinned sources and project citations:

- DeepDTA KIBA data directory at the pinned commit: [data/kiba](https://github.com/hkmztrk/DeepDTA/tree/a546a8433a6822e958f36171c4356ad6f414d623/data/kiba) and [data README](https://github.com/hkmztrk/DeepDTA/blob/a546a8433a6822e958f36171c4356ad6f414d623/data/README.md).
- GraphDTA pinned [README.md](https://github.com/thinng/GraphDTA/blob/6162245c6776684b391d30610850fe7077478435/README.md), identifying DeepDTA as the origin of its copied files.
- Original dataset deposit: [Zenodo 5105698](https://zenodo.org/records/5105698).
- Original publication: Tang et al. (2014), [doi:10.1021/ci400709d](https://doi.org/10.1021/ci400709d); Zenodo also supplies the [PubMed citation link](https://pubmed.ncbi.nlm.nih.gov/24521231/).
- Benchmark methodology citations: [DeepDTA](https://doi.org/10.1093/bioinformatics/bty593) and [GraphDTA](https://doi.org/10.1093/bioinformatics/btaa921).

### License, terms, and decision

For the **Zenodo deposit itself**, CC BY 4.0 permits sharing and adapting the licensed material, including for commercial purposes, subject to the license terms. Attribution must give appropriate credit, link the license, indicate changes, and avoid implying endorsement. See the [CC BY 4.0 deed](https://creativecommons.org/licenses/by/4.0/) and [legal code](https://creativecommons.org/licenses/by/4.0/legalcode). The Zenodo record asks users to cite Tang et al. and the article at DOI 10.1021/ci400709d.

That license evidence does not conclusively establish the license chain for the **exact local DeepDTA package**. The pinned DeepDTA package performs benchmark curation/transformation and provides fold-index files; its manifest has no declared package license. GraphDTA says it copied those files from DeepDTA and its package manifest is likewise unresolved. The project's configuration therefore correctly separates `source_license: CC BY 4.0` for the Zenodo deposit from `derived_bundle_license: unresolved` for the local benchmark files.

**Academic/research training:** The 2026-12-14 email approval and project-owner attestation authorize the scoped private-repository use described in the addendum. The upstream Zenodo deposit's CC BY 4.0 does not independently settle the license chain for the exact derived DeepDTA/GraphDTA package.

**Attribution:** Cite Jing Tang and the 2014 paper, include the Zenodo dataset DOI and CC BY 4.0 link, and state changes made to the licensed material (such as filtering, format conversion, or transformations) if relying on the Zenodo grant. Also cite DeepDTA and GraphDTA for the benchmark package and split methodology. Do not imply the authors endorse this project.

**Redistribution and trained weights:** The CC BY 4.0 deposit permits redistribution of licensed material with required attribution and change notices; the exact GitHub benchmark package remains unresolved. The reviewed license record does not specifically determine whether a model checkpoint trained on these data is Adapted Material or grant a distinct license to trained weights. Seek a rights-holder/institutional determination that addresses checkpoints and other derived artifacts separately. Until then, do not redistribute the local package or benchmark-trained weights.

## 4. Intended-use compatibility matrix

| Intended use | DAVIS exact pinned bundle | KIBA exact pinned bundle | Decision basis |
|---|---|---|---|
| Private local training, validation, and fixed-test evaluation | **Authorized conditionally** | **Authorized conditionally** | The repository must be verified private immediately before each benchmark access. The bundle-license status remains separate and unresolved. |
| Aggregate metrics, plots, and reports in the private repository | **Authorized conditionally** | **Authorized conditionally** | The owner attested to private-repository aggregate-result upload. Public publication is not authorized by this record. |
| Sharing raw or processed benchmark files | **Unresolved; do not redistribute** | **Unresolved for the local package; do not redistribute** | DAVIS has no explicit dataset license found. KIBA's Zenodo license applies to its deposit, but exact derived package chain is unconfirmed. |
| Sharing trained checkpoints/weights | **Unresolved; hold private** | **Unresolved; hold private pending separate determination** | No weight-specific authorization or settled derivative-work analysis was found. |
| Use of a Kaggle copy | Not applicable to the pinned source | Not applicable to the pinned source | No Kaggle mirror appears in the repository's configured provenance. A separate mirror needs its own version, terms, and provenance audit. |

## 5. Current readiness and remaining rights work

The 2026-12-14 approval record and project-owner scope attestation have been added to the existing configuration and governance records. The gate enables only the recorded private-repository operations, retains the exact source pins, and requires an authenticated live GitHub visibility check before every benchmark access. This is a scoped use authorization record, not a general license determination.

Before local benchmark verification or training, run the gated verification from the authenticated Windows PowerShell environment. The full SHA-256, manifest, row-count, pairing, and split verification has **not** been completed by this isolated audit session. The gate must remain closed if `gh` cannot confirm the repository identity and private visibility.

Remaining rights questions are separate from this scoped permission:

1. The exact DAVIS DeepDTA/GraphDTA bundle still has no independently established general license. Do not publicly redistribute it.
2. The exact derived KIBA bundle license chain remains unresolved even though the upstream Zenodo deposit is CC BY 4.0. Preserve the attribution and change notices required by that upstream license where applicable.
3. This approval does not authorize public release of checkpoints/weights, cloud upload, or publication outside the private repository. Keep those materials private unless separately authorized.
4. After the local verification gate passes, preserve pinned versions and use the existing validation-only model-selection protocol. Keep the fixed test set out of model selection.

## 6. Findings and limitations

- **DAVIS decision:** Scoped private project use is authorized by the 2026-12-14 approval record, subject to live private-repository verification. A general source/bundle license remains unstated.
- **KIBA decision:** Scoped private project use is authorized by the 2026-12-14 approval record, subject to live private-repository verification. CC BY 4.0 covers the cited Zenodo deposit; the exact derived package license chain remains unresolved.
- The scoped private-use approval is user-reported and recorded, not independently authenticated against the original private email by this audit. Its exact text and limits are transcribed from the user's supplied details.
- The repository's own `docs/DATA_GOVERNANCE.md`, `configs/benchmarks.json`, manifests, and historical audit distinguish scoped use permission from upstream and derived-bundle license status.
- This is a provenance and engineering governance review, not legal advice. The final determination for use and model-weight distribution must come from the rights holder or the institution's authorized process.

## Sources

- [Davis et al. (2011), Nature Biotechnology article and supplementary tables](https://www.nature.com/articles/nbt.1990)
- [University of Turku DAVIS data page and citation instruction](https://staff.cs.utu.fi/~aatapa/data/DrugTarget/)
- [Pahikkala et al. (2015), Toward more realistic drug-target interaction predictions](https://doi.org/10.1093/bib/bbu010)
- [Tang et al. (2014), KIBA original publication](https://doi.org/10.1021/ci400709d)
- [KIBA Zenodo deposit, record 5105698](https://zenodo.org/records/5105698)
- [Creative Commons Attribution 4.0 deed](https://creativecommons.org/licenses/by/4.0/) and [legal code](https://creativecommons.org/licenses/by/4.0/legalcode)
- [Pinned DeepDTA data README](https://github.com/hkmztrk/DeepDTA/blob/a546a8433a6822e958f36171c4356ad6f414d623/data/README.md)
- [Pinned GraphDTA README](https://github.com/thinng/GraphDTA/blob/6162245c6776684b391d30610850fe7077478435/README.md)
- Project evidence: `configs/benchmarks.json`; `reports/data/{davis,kiba}_{DeepDTA,GraphDTA}_manifest.json`; `reports/data/{davis,kiba}_audit.json`; `docs/DATA_GOVERNANCE.md`; `docs/EXPERIMENT_PROTOCOL.md`; `src/xai_gat_dta/data/authorization.py`.
