# 02 — Data governance and published benchmark contract

## Approved primary datasets

| Dataset | Processed DeepDTA benchmark expectation | Target | Original source |
|---|---|---|---|
| DAVIS | 68 drugs × 442 targets; 30,056 observed entries | pKd derived from nM Kd | Davis et al., Nature Biotechnology (2011), https://doi.org/10.1038/nbt.1990 |
| KIBA | 2,111 drugs × 229 targets; 118,254 observed entries | Original processed KIBA score | Tang et al., JCIM (2014), https://doi.org/10.1021/ci400709d |

These counts describe the processed benchmark and are expectations to check, not actual downloaded results. DAVIS original experimental study and processed subset have different compound counts. Never substitute the original complete study for the exact benchmark subset.

Official benchmark data: https://github.com/hkmztrk/DeepDTA/tree/master/data  
Author data instructions: https://github.com/hkmztrk/DeepDTA/blob/master/data/README.md  
Independent benchmark copy/implementation: https://github.com/thinng/GraphDTA

## Download and provenance

Use the two official author repositories; resolve and record actual immutable Git commit hashes before download. For each of `davis` and `kiba` obtain:

- `ligands_can.txt`: ordered JSON dictionary of ligand IDs → canonical SMILES.
- `proteins.txt`: ordered JSON dictionary of protein IDs → amino-acid sequence.
- `Y`: original affinity matrix, in legacy pickle serialization.
- `folds/train_fold_setting1.txt`: five original development folds.
- `folds/test_fold_setting1.txt`: fixed test indices.

Implement `scripts/bootstrap_data.py --dataset {davis,kiba,all}` with timeouts, HTTP error handling, atomic writes, explicit source revision and SHA-256 manifests. Prefer a local clone of the verified upstream repository or immutable raw URLs. No silent fallback to unverified mirrors. Do not unpickle arbitrary uploads or untrusted URLs; pickle can execute code. Restrict the legacy matrix ingestion to the pinned, verified author source; examine the serialization and use a restricted parser/isolated conversion process if needed. Never enable arbitrary object loading for unrelated inputs. Record checksum and origin, convert to a safe numeric format (e.g., `.npz` with non-object arrays), and keep pickle out of general ingestion.

Create `data/README.md` and `docs/DATA_GOVERNANCE.md` documenting each paper, file URL, exact upstream SHA, access date, data-use/license terms, and processing history. Record provenance even if license is unclear. Peer review validates source quality; it does not automatically grant redistribution rights. Obtain approval/permission where required for use; do not commit or redistribute raw data or derived row-level records until terms are verified. A download/reproduction script and official links satisfy the requested dataset submission route if redistribution is restricted.

## Canonical sample identity and split semantics

Preserve ligand and protein dictionary insertion order exactly; do not sort IDs. Verify `Y.shape == (len(ligands), len(proteins))`. In the upstream benchmark, indices refer to observed entries in row-major matrix traversal:

```python
rows, cols = np.where(~np.isnan(Y))
# sample_index i points to (rows[i], cols[i])
```

This is NOT the flattened full matrix index when missing entries exist. Use the identical observed order for both datasets. Follow the original source for any conversion to float or legacy string decoding. Reject infinities and malformed numeric entries; never replace NaNs with zero. Verify nonmissing DAVIS values are positive before transformation. For DAVIS only:

```python
pKd = 9.0 - np.log10(kd_nM)
```

KIBA scores retain their original processed scale. No second transformation or label normalization unless experimentally justified, fitted on training data only, inverse-transformed for metrics, and separately documented. Keep original values for audit.

Create safe processed records with stable `sample_index`, `drug_id`, `target_id`, `row_idx`, `col_idx`, `affinity_raw`, `affinity`, `split`, `dev_fold`. Use `drug_id` and `target_id` to join cached features, not positional arrays after sorting. Store entities in separate tables; avoid duplicated protein sequences for every pair. Maintain a schema version and deterministic output.

Audit all development and test fold index sets:

- All indices are integers in `[0, n_observed)`; no repeated indices within or across folds.
- Five development folds and the fixed test fold are disjoint and cover all observed entries exactly once.
- Decode every fold index to `(drug_id, target_id)` and compare canonical membership/order and labels across the two author repositories. Compare raw file SHA-256 too, but semantic equality is authoritative if serialization differs.
- Check duplicate canonical drug structures or identical target sequences; report possible entity aliasing and overlap across folds without changing the published Setting 1 split.
- Expected sizes for the processed benchmark: DAVIS total 30,056; KIBA total 118,254. Derive fold sizes from actual files rather than inventing counts. Stop on discrepancies, document them and reconcile with the original source before proceeding.
- For each source file, capture SHA-256 and byte size. Store sample-level split hashes and aggregate counts in `reports/data/{dataset}_audit.json` without restricted row-level contents.

## Development and evaluation protocol

**Primary protocol:** keep the published five development folds and separate test set fixed. For each development run, train on four development folds and validate on the fifth. Choose hyperparameters/checkpoint strategy on mean development validation MSE only. Define a fixed refit epoch rule before test evaluation (e.g., median best epoch across development folds); refit on all five development folds with that rule and evaluate on fixed test once per predeclared seed. Use the same membership and protocol for all three models. Report seed-level metrics and mean ± standard deviation (suggested seeds 42, 123, 2026; freeze before test). Record all random seeds and environment. Development folds must never be mixed with test during optimization. If resource limits force one predeclared fold or fewer seeds, document as a deviation and apply identically; obtain instructor approval if necessary.

**Published protocol vs clean reruns:** the GraphDTA README explicitly describes a `training.py` procedure selecting by test MSE and a validation-based alternative. Inspect upstream code at pinned commit. Never use the test-selected checkpoints in the main comparison. Published scores are context only and may not be strictly comparable to clean reruns even though test membership is identical. Obtain instructor sign-off on using identical original split/metrics with a corrected validation-only model-selection procedure. Do not claim exact protocol replication if changed. If the instructor requires identical original implementation including test selection, flag methodological conflict rather than silently contaminating the test set.

## Two mandatory baselines

| Model | Citation | Source |
|---|---|---|
| DeepDTA (CNN drug + CNN protein) | Öztürk et al. (2018), Bioinformatics, https://doi.org/10.1093/bioinformatics/bty593 | https://github.com/hkmztrk/DeepDTA |
| GraphDTA (graph drug + CNN protein) | Nguyen et al. (2021), Bioinformatics, https://doi.org/10.1093/bioinformatics/btaa921 | https://github.com/thinng/GraphDTA |

Reproduce DeepDTA architecture and published GraphDTA variants. Predeclare GraphDTA-GIN for DAVIS and GraphDTA-GAT-GCN for KIBA if consistent with original tables; alternatively select one variant on development folds and explain. Do not choose the variant by our test performance. Verify variant details, original preprocessing, sequence vocabularies/lengths, pooling, loss, and reported metrics against the papers and upstream code. Document porting differences and original license before copying any code. Run both models ourselves; a table of published numbers alone is not benchmarking.

## Metrics and reporting

Use MSE and Concordance Index as published, plus RMSE required by the course. Validate CI against the upstream implementation including true-label ties and predicted ties; implement efficient exact CI for larger sets, tested against brute-force fixtures. Report metrics on unnormalized benchmark label scales. No invented thresholds or AUROC/F1 for the primary regression task.

Prepare an experiment table with dataset, model, variant, protocol ID, config hash, seed, fold hash, validation MSE, test MSE, test RMSE, test CI, parameter count, runtime, environment and git commit. Published results and reproduced results must be separately labeled. Baseline paper scores should be transcribed only after checking exact source tables. Do not imply one metric proves clinical utility.

## P1 EDA and acceptance tests

Generate actual dataset dimension/count tables, missingness, affinity distribution, SMILES lengths, protein lengths, fold-size and target/drug overlap tables; report invalid SMILES or unusual sequences. No row deletion from the primary benchmark to make a model work. Handle invalids explicitly or stop and request a documented protocol revision. Fit no model on test data; seal test labels after integrity/required dataset summary audit. Avoid test-driven plots or decisions; use development data for detailed exploratory modelling.

Expected commands (implement these interfaces):

```bash
python scripts/bootstrap_data.py --dataset all
python scripts/audit_splits.py --dataset all
python scripts/run_eda.py --dataset all
python -m pytest -q
```

P1 is complete only if verified files are retrieved, actual counts match expected or are scientifically reconciled, original folds match across repositories, preprocessing can be repeated, audit artifacts exist, and tests pass. If blocked, leave clear instructions and a reproducible partial scaffold; do not fake downloaded files or counts.
