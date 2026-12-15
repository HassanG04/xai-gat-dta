# Development regression diagnostics

Use this workflow for local scratch runs that record a manifest and per-model
`best-development.pt` files. It opens only the original four training folds and
one validation fold, after verifying private repository access. Use the project
environment, set `XAI_DATA_PARENT` when needed and keep outputs in ignored local
storage. Use a fresh output path on every invocation.

```sh
python scripts/diagnose_regression.py all --source artifacts/gpu-dev/development --output artifacts/diagnostics/run-01
```

The command takes one CPU snapshot of each graph checkpoint. A running job may
advance between reads. Use the recorded source hash, model, fold, epoch and seed
to identify the snapshot. For repeatable comparisons use a frozen copy of the
source folder. No saved model in the source folder is changed.

## Interpreting the report

- Compare training and validation at **the same weights with dropout disabled**.
  The online training loss also includes dropout and earlier optimizer steps.
- Signed bias is mean prediction minus observation. A negative value means
  underprediction. The baseline predicts the training mean on every validation row.
- The probe switches dropout on a fixed training sample. The attention-only
  setting enables dropout in graph attention layers. The other-only setting
  activates the remaining dropout. A single stochastic probe indicates sensitivity
  to mode and does not prove the cause of every error.
- The exploratory correction adds the mean **training** residual to the output
  bias once. It preserves the ranking of predictions. The adjusted checkpoint
  already includes the change. Never add the offset again.
- Compare unadjusted and adjusted RMSE, MAE and the fraction of rows with absolute
  error at most 0.5 or 1.0. The JSON stores counts and denominators. These
  descriptive tolerances are in pKd on DAVIS and KIBA score units on KIBA.
  They are not interchangeable and have no predefined pass threshold.

## Separate from-scratch experiment

For a new development run on either graph model, add
`--initialize-training-mean` to `scripts/train.py` with a new output directory.
This initializes just the last bias to the fold's training mean. The other
parameters retain their scratch initialization. This option has its own
development protocol identifier and cannot satisfy the original refit receipt.
The original command line and published comparison defaults are unchanged.

Treat both changes as exploratory. Compare each against its own unmodified
control across the same development folds and seeds before selecting a recipe.
Keep the fixed test set closed. Avoid claims of published reproduction for
modified baselines. No development checkpoint qualifies as a final refit.

## GATv2-CNN investigation, 16 December 2026

I compared the saved development weights in evaluation mode on the four
training folds and fold 0 validation rows, using seed 42. The runner had
selected the snapshots by unadjusted validation MSE. Both CPU evaluations
reproduced the logged validation RMSE within 0.0001. All values below are
in the dataset's own units. Fixed tests remained sealed.

| Dataset and epoch | Training RMSE | Validation RMSE | Validation bias | MSE from squared bias | Training offset | Adjusted validation RMSE | Mean baseline RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| DAVIS 17 | 1.0415 | 1.0482 | −0.7219 | 47.4% | +0.7277 | 0.7600 | 0.8957 |
| KIBA 2 | 2.4735 | 2.4702 | −2.3593 | 91.2% | +2.3605 | 0.7319 | 0.8328 |

Training and validation were similarly biased at the same weights. The
online training loss measures a different quantity because training uses
dropout and the weights change between batches. Squared bias divided by
MSE measures the share of error due to the average shift. To correct the
shift, the diagnostic adds the mean residual of **training rows only** to
the intercept on a CPU copy. It leaves pair rankings unchanged, so this
result alone cannot show better discrimination. After correction the
validation MAE was 0.5286 on DAVIS and 0.4978 on KIBA.

The diagnostic used 20,036 training and 5,010 validation records for DAVIS
and 78,836 training and 19,709 validation records for KIBA. The local JSON
records the complete source and adjusted hashes. Source SHA-256 prefixes
were `229673d2b125a898` and `7cc595a9be9ba31a`, respectively.

### Where the shift appears

The probe held 128 randomly sampled training rows and their weights fixed.
It averaged four dropout masks per row using seeds 42–45. Values show the
mean change in prediction relative to evaluation. For each pooling column
only that block of the clean input to the regression head was replaced
with its counterpart from the node-dropout pass.

| Dataset | Head dropout only | Node dropout only | Max block only | Mean block only |
|---|---:|---:|---:|---:|
| DAVIS | +0.5406 | +0.2016 | +0.2083 | −0.0053 |
| KIBA | +2.1206 | +0.4373 | +0.4450 | −0.0077 |

The largest shift arose inside the regression head. Max pooling accounted
for most of the node effect. These probes interact through nonlinear layers
and should not be summed. They do not identify the cause of every residual.
An optional variant disables dropout in attention and node features and
moves the head's dropout to immediately before the final linear layer.
There the expected prediction at fixed weights equals the evaluation
prediction. This still permits optimization noise and generalization error.

### Matched scratch pilot

The CPU pilot sampled 512 training rows and 128 separate validation rows per
dataset, without replacement. All four arms used the same records, seed 42,
initial feature weights, shuffle order and 16 AdamW updates (one epoch).
The mean option sets only the initial output bias using those 512 training
labels. No post-training offset was applied to the pilot.

| Dataset | Original RMSE | Final-layer dropout only | Mean initialization only | Both changes | Mean baseline |
|---|---:|---:|---:|---:|---:|
| DAVIS | 0.8021 | 1.4085 | 0.8152 | 0.8097 | 0.8033 |
| KIBA | 2.1357 | 3.4893 | 0.8347 | 0.8346 | 0.8371 |

Changing dropout alone worsened the one-epoch result on both samples. Mean
initialization accounted for nearly all the early KIBA improvement. The
combined variant did not beat the original on DAVIS. Results near the mean
baseline are weak evidence of learning. These pilots have different sample
sizes and budgets from the full-fold diagnostics above. Keep the original
defaults until matched full-fold trials justify a change.

### Repeating the investigation

Use the [local environment](TRAINING_EXECUTION_GUIDE.md), authenticated
private access and fresh local destinations. The first command reads the
current best snapshots, which may change during training. The second
creates four independent scratch runs per dataset on CPU.

```sh
python scripts/diagnose_regression.py all --model gatv2 --source artifacts/gpu-dev/recovered --output artifacts/gatv2-study/probe-02
python scripts/compare_gatv2_dropout.py all --pilot --output artifacts/gatv2-study/paired-02
```

For full development trials omit `--pilot`, specify `--fold` and `--seed`,
and reserve a separate directory per combination. Use `--device cuda` only
after the current GPU study finishes. Compare all five folds and seeds 42,
123 and 2026 with identical budgets and validation-MSE selection. Preserve
failed trials. The comparison receipt is development-only and cannot be
used as the primary refit receipt. Keep all checkpoints and predictions local.
