# Data layout and dictionary

Only this dictionary belongs in Git under `data/`. The
[synthetic notebook](../notebooks/XAI_GAT_DTA_Regression.ipynb) runs without benchmark files.
For DAVIS or KIBA, first check the [authorization record](../docs/DATA_GOVERNANCE.md).
The recorded approval requires a live private-repository check before benchmark access.
If that check fails, stop the benchmark workflow.

## Sources and verification

The [dataset instructions](../DATASET_INSTRUCTIONS.md) list acquisition commands
and checksums. Each pinned source supplies two ordered entity dictionaries, the
numeric affinity matrix `Y`, five development folds in one file and the fixed test
indices in another. See [source pins](../configs/benchmarks.json) and
[source manifests](../reports/data/). Generated audits and EDA reports remain local. All paths below are relative to `data/`.

| Local path | Content |
|---|---|
| `raw/<source>/<commit>/<dataset>/` | Immutable, digest-checked source bytes. |
| `processed/v1/<dataset>/drugs.csv` | Ordered drug_id and original canonical SMILES. |
| `processed/v1/<dataset>/targets.csv` | Ordered target_id and sequence. |
| `processed/v1/<dataset>/affinity_raw.npy` | Numeric matrix preserving original labels and NaNs. Restricted integrity input. |
| `processed/v1/<dataset>/development.csv` | Five development folds in original within-fold order. |
| `processed/v1/<dataset>/test.csv` | Sealed test partition for final evaluation. |

## Interaction fields

| Pair field | Meaning |
|---|---|
| sample_index | Zero-based ordinal among non-NaN observations in row-major traversal. |
| row_idx, col_idx | Zero-based matrix coordinates. |
| drug_id, target_id | Foreign keys into the entity tables. |
| affinity_raw | Original nM Kd for DAVIS or processed KIBA score. |
| affinity | DAVIS pKd = 9 − log10(Kd in nM), or unchanged KIBA score. |
| split, dev_fold | development with fold 0–4, or test with a blank dev_fold. |

Missing KIBA measurements stay absent from the interaction tables. Apply the
DAVIS conversion once during preprocessing. Training reads the modeled `affinity`
from the development export. The study kept both independent tests sealed.

## Integrity checks

Audit digests cover one compact JSON array per line in upstream fold order. Fields are sample ordinal, drug ID, target ID, raw label and model label. Labels use hexadecimal floats. Each UTF-8 line ends in LF. JSON escaping uses ASCII. Digests verify both identity and order.

Detailed affinity and length distributions use only the five development folds. Quality diagnostics and overlap counts cover all entities/folds and retain aliases. For EDA, canonicalization uses RDKit isomeric SMILES with no salt stripping, tautomer merging or sequence normalization. Duplicate excess counts repeated IDs beyond the first distinct representation. In overlap tables the test fold is numbered 5. Unknown residues are reported against the 20 standard amino acids.
