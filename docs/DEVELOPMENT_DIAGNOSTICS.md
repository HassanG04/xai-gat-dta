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
