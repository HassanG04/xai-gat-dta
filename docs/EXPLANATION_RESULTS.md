# Explanations and structural evidence

Across 90 fitted checkpoints, removing the highest-ranked input groups changed predictions more than a random mask in **78 of 90** comparisons. Only ten distinct validation examples underlie these comparisons. The proposed GATv2-CNN had weak agreement between KIBA group attributions across seeds, even when masking influential groups changed the prediction.

## Study design

We selected the lowest validation sample index in each of the five folds on each dataset before examining attribution scores. The three models and three seeds used the same example within a fold. Each model contributes 15 observations per dataset. The [protocol](REPEATED_DEVELOPMENT.md) specifies 128 Integrated Gradients (IG) steps, zero references, 32-residue windows and two sets of 16 grouped Shapley permutations. We also evaluated 90 matched models with freshly randomized weights. These are diagnostic comparisons on selected validation checkpoints. They do not use the fixed test partitions.

## Masking

For each checkpoint we zeroed roughly one fifth of the groups, rounded down with at least one group. We ranked groups by the absolute mean of the two Shapley estimates. Each comparison used one seeded random mask of the same size. The three change columns give median absolute changes in prediction, in pKd on DAVIS and KIBA units on KIBA. Counts use strict inequalities within a case.

| Dataset | Model | Top | Random | Bottom | Top > random | Top > bottom |
|---|---|---:|---:|---:|---:|---:|
| DAVIS | GATv2-CNN | 0.5254 | 0.0717 | 0.0106 | 14/15 | 15/15 |
| DAVIS | GraphDTA-GAT | 0.9942 | 0.1186 | 0.0339 | 12/15 | 15/15 |
| DAVIS | AttentionDTA | 0.0632 | 0.0381 | 0.0253 | 11/15 | 13/15 |
| KIBA | GATv2-CNN | 0.9691 | 0.2150 | 0.0884 | 12/15 | 14/15 |
| KIBA | GraphDTA-GAT | 0.6071 | 0.0748 | 0.0053 | 15/15 | 15/15 |
| KIBA | AttentionDTA | 1.8580 | 0.1263 | 0.0462 | 14/15 | 15/15 |

A large change measures sensitivity to masking. Zeroing features can create unusual inputs. It does not establish that a group causes binding or that a model is more accurate.

## Completeness and repeatability

Absolute IG residuals measure the gap between the summed attributions and the change from the reference prediction. The largest absolute grouped SHAP residual was below 0.000001. A small residual alone does not ensure a stable ranking. The repeat column gives the median per-case mean absolute difference between the two Shapley runs. Partial coverage counts truncated protein inputs across the 15 selected model cases, not across the entire dataset.

| Dataset | Model | Median absolute IG residual | Maximum | SHAP repeat difference | Partial proteins |
|---|---|---:|---:|---:|---:|
| DAVIS | GATv2-CNN | 0.0021 | 0.0140 | 0.0183 | 0/15 |
| DAVIS | GraphDTA-GAT | 0.0038 | 0.0126 | 0.0187 | 12/15 |
| DAVIS | AttentionDTA | 0.0022 | 0.0033 | 0.0079 | 0/15 |
| KIBA | GATv2-CNN | 0.0118 | 0.0900 | 0.1609 | 0/15 |
| KIBA | GraphDTA-GAT | 0.0050 | 0.0146 | 0.0130 | 0/15 |
| KIBA | AttentionDTA | 0.0111 | 0.0372 | 0.0301 | 0/15 |

## Stability across training seeds

Median cosine similarities compare the signed IG atom and residue vectors and the signed grouped SHAP vectors. The first three columns compare pairs of trained seeds on each case. The last three compare a trained checkpoint with its randomized control. A cosine of 1 means matching direction, 0 means orthogonal directions and −1 means opposite directions.

| Dataset | Model | Atom | Residue | SHAP | Control atom | Control residue | Control SHAP |
|---|---|---:|---:|---:|---:|---:|---:|
| DAVIS | GATv2-CNN | 0.1545 | 0.0375 | 0.5886 | -0.0865 | -0.0080 | -0.0731 |
| DAVIS | GraphDTA-GAT | 0.6499 | 0.3531 | 0.8198 | 0.0024 | 0.0163 | 0.0507 |
| DAVIS | AttentionDTA | 0.0257 | 0.0108 | 0.3508 | -0.0806 | -0.0154 | -0.1492 |
| KIBA | GATv2-CNN | 0.2578 | 0.2091 | 0.0837 | -0.0464 | -0.0116 | 0.1331 |
| KIBA | GraphDTA-GAT | 0.4042 | 0.1657 | 0.9495 | 0.1598 | 0.0343 | 0.0547 |
| KIBA | AttentionDTA | 0.1877 | 0.0397 | 0.8996 | 0.0684 | 0.0023 | -0.8339 |

Zero vectors have undefined cosine similarity. For KIBA GraphDTA-GAT, the residue medians use 8 of 15 seed comparisons and 11 of 15 randomized comparisons. All other medians use 15. GATv2-CNN's KIBA grouped SHAP agreement across seeds falls below the randomized comparison. Treat individual explanations as exploratory.

## Contacts inferred from experimental structures

The [predefined structural screen](STRUCTURAL_SCREEN.md) matched two DAVIS examples to EGFR domains ([1M17](https://www.rcsb.org/structure/1M17) and [1XKK](https://www.rcsb.org/structure/1XKK), [UniProt P00533](https://www.uniprot.org/uniprotkb/P00533/entry)). No exact KIBA pair met the criteria. These examples form a separate structural analysis. We recomputed contacts from the archived PLIP reports, checked the coordinate and sequence hashes, and verified the mapped contact sets against all 18 saved IG results.

Each model contributes six evaluations over the two structures and three seeds. We counted contact matches among the highest absolute IG scores for the top fifth of ligand atoms rounded up and ten visible residues. Uniform expectations sum the expected overlap for each selection of the same size. Counts include repeated positions across seeds.

| Model | Atom hits / selected | Uniform expectation | Residue hits / selected | Uniform expectation | Runs with a residue hit |
|---|---:|---:|---:|---:|---:|
| GATv2-CNN | 18/42 | 12.10 | 4/60 | 0.47 | 2/6 |
| GraphDTA-GAT | 17/42 | 12.10 | 2/60 | 0.57 | 2/6 |
| AttentionDTA | 10/42 | 12.10 | 0/60 | 0.47 | 0/6 |

The proposed model matched 18 of 42 selected atom positions and 4 of 60 selected residue positions. Only two of its six evaluations had a residue hit. Across the repeated evaluations each model had 60 reference atom contacts and 57 reference residue contacts, all visible. The protein lengths differ by model, so the uniform expectations vary. The second structure allowed two equivalent atom mappings. These are descriptive counts from a single target, with no independent mapping review or population-level significance claim.

## Reproduction

With the [local setup](TRAINING_EXECUTION_GUIDE.md) and the original ignored study, explanation and contact directories, run `python scripts/report_explanations.py`. The verifier rechecks the development grid, selected examples, attribution receipts, plot integrity, similarity calculations, structural mappings and aggregate counts. Its last output line contains aggregate JSON. Keep local logs and case files private.
