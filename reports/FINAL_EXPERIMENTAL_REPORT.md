# XAI-GAT-DTA development study

**Explainable Drug-Target Interaction**

Hassan Gebril and Mahmoud Maher El-Said · 20 December 2026

## Research question and finding

Can a model that uses chemical bonds and full protein sequences predict
binding affinity more closely than two established baselines? On the same
development folds, AttentionDTA produced the lowest error on both datasets.
GATv2-CNN placed second, ahead of our adapted GraphDTA-GAT. The order held
when we excluded the fold that informed the model design.

## Design

The [data audit](../DATASET_INSTRUCTIONS.md) preserved the original Setting 1
partitions. We converted DAVIS nanomolar measurements to pKd once and kept
observed KIBA scores in their original units. Missing entries contributed
nothing to training. Some distinct IDs represent identical structures and
sequences. The [overlap audit](../README.md#evidence-and-limits) limits
claims about new compounds and proteins.

The [three regressors](../docs/MODEL_IMPLEMENTATION.md) learned from random
initialization. GraphDTA-GAT uses a molecular graph and a protein CNN.
AttentionDTA uses two sequence CNNs with two-sided attention. The proposed
model combines three edge-aware GATv2 layers with masked protein convolutions
of widths 3, 5 and 7. All models predict a single continuous affinity.

We trained on four development folds and validated on the fifth, rotating
each fold through validation. Three seeds (42, 123 and 2026), three models,
two datasets and five folds produced 90 fits. We selected each checkpoint by
validation MSE and report scores from those same folds. This can make
estimates optimistic. We left both independent test sets sealed.

## Validation results

Each entry is the mean RMSE across seeds with its sample standard deviation.
Each seed contributes the mean of five fold scores. Lower values indicate
smaller errors within a dataset.

| Regressor | DAVIS, pKd | KIBA, score units |
|---|---:|---:|
| AttentionDTA | 0.4861 ± 0.0027 | 0.4425 ± 0.0010 |
| GATv2-CNN | 0.5193 ± 0.0068 | 0.4540 ± 0.0038 |
| Adapted GraphDTA-GAT | 0.6616 ± 0.0159 | 0.7324 ± 0.0165 |

Compared with our GraphDTA-GAT, GATv2-CNN reduced RMSE by 21.52% on DAVIS
and 38.01% on KIBA. Its RMSE exceeded AttentionDTA's by 6.83% and 2.60%.
The [full results](../docs/DEVELOPMENT_RESULTS.md) include MSE, MAE,
concordance, R², tolerance rates and sensitivity to excluding fold 0.

The [fold 0 pilot](../docs/REPEATED_DEVELOPMENT.md#earlier-model-selection)
favored using dropout only before the final linear layer and initializing its
bias with the four training folds' mean. It tested both changes individually
and together. The proposed single-width CNN and GCN replacements have
synthetic tests only. Their effects on benchmark scores remain unknown.

## What the explanations support

We used Integrated Gradients to assign contributions and grouped SHAP to
rank chemical fragments and protein windows. Masking highly ranked groups
changed predictions more than equal-size random masks in 78 of 90 comparisons.
These observations reuse ten validation examples. The proposed model's
KIBA group rankings varied substantially across seeds. A highlighted region
can influence a prediction without causing biological binding.

The [structural screen](../docs/EXPLANATION_RESULTS.md) found two eligible
DAVIS complexes for one target and no exact KIBA match. Across six runs,
GATv2-CNN selected 18 contact atoms among 42 atom selections and four contact
residues among 60 residue selections. Only two runs included a contact
residue. Repeated selections across seeds and the small panel preclude
general conclusions. Independent mapping review remains open.

## Scope of the conclusion

The [published baselines](../docs/DEVELOPMENT_RESULTS.md#published-results-for-context)
used different training or evaluation procedures. Our scores do not establish
a gain over either paper. The [protocol](../docs/EXPERIMENT_PROTOCOL.md)
requires further approval and separate runs for independent comparisons.
The [review guide](../SUBMISSION_README.md) identifies the evidence that can
be checked without training or accessing benchmark records.
