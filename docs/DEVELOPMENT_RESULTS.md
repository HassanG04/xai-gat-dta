# Matched development results

Training revision `9c458d76a94fd5ec289c73f2a852daf9a78d3f63` used 90 scratch fits. The fixed tests remained sealed.
Scores are unweighted fold means per seed, then mean ± sample standard deviation
over seeds 42, 123 and 2026. Lower RMSE is better within a dataset. DAVIS uses pKd
and KIBA uses KIBA scores. CI denotes concordance index. The fold used to select
each checkpoint also supplies its reported validation score. This can favor optimistic
estimates. The shared Setting 1 protocol differs from the published TCBB protocol.

## All five development folds

| Dataset | Model | RMSE | MSE | MAE | CI | R² |
|---|---|---:|---:|---:|---:|---:|
| DAVIS | Improved GATv2-CNN | 0.5193 ± 0.0068 | 0.2698 ± 0.0070 | 0.2970 ± 0.0071 | 0.8648 ± 0.0043 | 0.6624 ± 0.0091 |
| DAVIS | Adapted GraphDTA-GAT | 0.6616 ± 0.0159 | 0.4395 ± 0.0210 | 0.4033 ± 0.0146 | 0.8185 ± 0.0049 | 0.4499 ± 0.0276 |
| DAVIS | AttentionDTA | 0.4861 ± 0.0027 | 0.2363 ± 0.0026 | 0.2591 ± 0.0039 | 0.8854 ± 0.0033 | 0.7040 ± 0.0033 |
| KIBA | Improved GATv2-CNN | 0.4540 ± 0.0038 | 0.2062 ± 0.0035 | 0.2895 ± 0.0023 | 0.8412 ± 0.0020 | 0.7074 ± 0.0049 |
| KIBA | Adapted GraphDTA-GAT | 0.7324 ± 0.0165 | 0.5391 ± 0.0220 | 0.4882 ± 0.0129 | 0.6896 ± 0.0090 | 0.2350 ± 0.0312 |
| KIBA | AttentionDTA | 0.4425 ± 0.0010 | 0.1959 ± 0.0009 | 0.2741 ± 0.0011 | 0.8507 ± 0.0007 | 0.7220 ± 0.0013 |

## Sensitivity analysis excluding design fold 0

| Dataset | Model | RMSE | MSE | MAE | CI | R² |
|---|---|---:|---:|---:|---:|---:|
| DAVIS | Improved GATv2-CNN | 0.5178 ± 0.0054 | 0.2683 ± 0.0055 | 0.2970 ± 0.0041 | 0.8650 ± 0.0052 | 0.6639 ± 0.0073 |
| DAVIS | Adapted GraphDTA-GAT | 0.6752 ± 0.0163 | 0.4571 ± 0.0220 | 0.4154 ± 0.0170 | 0.8137 ± 0.0057 | 0.4274 ± 0.0290 |
| DAVIS | AttentionDTA | 0.4838 ± 0.0025 | 0.2340 ± 0.0024 | 0.2584 ± 0.0033 | 0.8858 ± 0.0030 | 0.7065 ± 0.0030 |
| KIBA | Improved GATv2-CNN | 0.4547 ± 0.0047 | 0.2068 ± 0.0043 | 0.2897 ± 0.0033 | 0.8407 ± 0.0027 | 0.7077 ± 0.0061 |
| KIBA | Adapted GraphDTA-GAT | 0.7306 ± 0.0243 | 0.5371 ± 0.0331 | 0.4838 ± 0.0195 | 0.6926 ± 0.0141 | 0.2411 ± 0.0471 |
| KIBA | AttentionDTA | 0.4423 ± 0.0013 | 0.1957 ± 0.0011 | 0.2741 ± 0.0008 | 0.8504 ± 0.0009 | 0.7234 ± 0.0016 |

## What the comparison establishes

Across the same five development folds and three random seeds, GATv2-CNN
reduced mean validation RMSE relative to the adapted GraphDTA-GAT by
**21.52% on DAVIS** and **38.01% on KIBA**. Its RMSE exceeded the local
AttentionDTA implementation by **6.83%** and **2.60%**, respectively.
These differences use the full-precision mean RMSE of each baseline as
the denominator. Excluding fold 0, which informed the design, preserves
the order of the three models. Validation informed checkpoint selection
in both analyses.

## Prediction tolerances

Each entry is the mean percentage of validation predictions within the
stated absolute error margin across 15 fits. Local replay of every saved
checkpoint reproduced the original MAE and RMSE within 0.0001. These are
descriptive margins in pKd on DAVIS and KIBA score units on KIBA. They
are neither classification accuracies nor validated biological thresholds.

| Dataset | Model | Within ±0.5 | Within ±1.0 |
|---|---|---:|---:|
| DAVIS | AttentionDTA | 82.15% | 93.46% |
| DAVIS | GATv2-CNN | 80.17% | 92.69% |
| DAVIS | Adapted GraphDTA-GAT | 74.77% | 89.32% |
| KIBA | AttentionDTA | 83.83% | 95.43% |
| KIBA | GATv2-CNN | 82.50% | 95.22% |
| KIBA | Adapted GraphDTA-GAT | 68.79% | 86.73% |

On KIBA, the mean within-fold standard deviation of the adapted
GraphDTA-GAT predictions was 0.383 against 0.839 for the observed values.
Thirteen of 15 fits stopped before epoch 50. The two fits that reached
epoch 50 had lower mean RMSE (0.6211 versus 0.7495), but continued training
depended on validation improvement. This association does not identify
the effect of a longer training budget.

## Published results for context

[Nguyen et al., Tables 2 and 3](https://academic.oup.com/bioinformatics/article/37/8/1140/5942970)
report the following test results for their GAT variant. These are the
GAT rows specifically, without selecting the best variant per dataset.

| Published model | Dataset | Test MSE ↓ | Test CI ↑ |
|---|---|---:|---:|
| GraphDTA-GAT | DAVIS | 0.232 | 0.892 |
| GraphDTA-GAT | KIBA | 0.179 | 0.866 |

The published GAT test MSE is numerically lower and CI higher than the
proposed model’s development scores on both datasets. The evaluation
partitions differ. Our results do not establish a gain over either paper.

The [project's GAT implementation](../src/xai_gat_dta/models/graphdta.py)
uses ELU after its second graph layer, an extra ReLU after the protein
projection and fixed zero padding. The [original GAT code](https://github.com/thinng/GraphDTA/blob/6162245c6776684b391d30610850fe7077478435/models/gat.py)
uses ReLU after that graph layer, a linear protein projection and a trainable
embedding at index zero. The [authors’ validation script](https://github.com/thinng/GraphDTA/blob/6162245c6776684b391d30610850fe7077478435/training_validation.py)
specifies 1,000 epochs and a batch size of 512. Our budget was 50 epochs,
batches of 32 and patience of eight. This study cannot isolate the effect
of any individual change.

For [Zhao et al., AttentionDTA](https://pubmed.ncbi.nlm.nih.gov/35471889/),
the [separate TCBB protocol](EXPERIMENT_PROTOCOL.md) requires independently
verified file order and split membership. The local AttentionDTA scores
above use the shared development folds. No TCBB test score is claimed.
