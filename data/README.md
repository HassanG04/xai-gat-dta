# Data layout and dictionary

Run commands from the repository root. The five expected upstream files per dataset are the two ordered entity dictionaries, the numeric affinity matrix Y, the five development folds file and the fixed test indices file. See `configs/benchmarks.json` for their path-by-path identity.

| Local path | Content |
|---|---|
| `raw/<source>/<commit>/<dataset>/` | Immutable, digest-checked source bytes. |
| `processed/v1/<dataset>/drugs.csv` | Ordered drug_id and original canonical SMILES. |
| `processed/v1/<dataset>/targets.csv` | Ordered target_id and sequence. |
| `processed/v1/<dataset>/affinity_raw.npy` | Numeric matrix preserving original labels and NaNs. Restricted integrity input. |
| `processed/v1/<dataset>/development.csv` | Five development folds in original within-fold order. |
| `processed/v1/<dataset>/test.csv` | Sealed test partition for final evaluation. |

| Pair field | Meaning |
|---|---|
| sample_index | Zero-based ordinal among non-NaN observations in row-major traversal. |
| row_idx, col_idx | Zero-based matrix coordinates. |
| drug_id, target_id | Foreign keys into the entity tables. |
| affinity_raw | Original nM Kd for DAVIS or processed KIBA score. |
| affinity | DAVIS pKd = 9 − log10(Kd in nM), or unchanged KIBA score. |
| split, dev_fold | development with fold 0–4, or test with a blank dev_fold. |

Audit digests cover one compact JSON array per line in upstream fold order. Fields are sample ordinal, drug ID, target ID, raw label and model label. Labels use hexadecimal floats. Each UTF-8 line ends in LF. JSON escaping uses ASCII. Digests verify both identity and order.

Detailed affinity and length distributions use only the five development folds. Quality diagnostics and overlap counts cover all entities/folds and retain aliases. For EDA, canonicalization uses RDKit isomeric SMILES with no salt stripping, tautomer merging or sequence normalization. Duplicate excess counts repeated IDs beyond the first distinct representation. In overlap tables the test fold is numbered 5. Unknown residues are reported against the 20 standard amino acids.
