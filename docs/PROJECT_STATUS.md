# Project status

The course project implements three from-scratch regressors, matched
development validation, attribution checks and an exploratory structural
screen. [PR #4](https://github.com/HassanG04/xai-gat-dta/pull/4) merged into
`main` at `0b254da` and the submission tag is `v1.0-submission`.
The [review guide](../SUBMISSION_README.md) covers the current source layout.

## What you can verify here

- Run the [synthetic notebook and tests](../README.md#quick-start) without any benchmark files or credentials.
- Inspect the [models](MODEL_IMPLEMENTATION.md), [input representation](MOLECULAR_GRAPH_DESIGN.md) and [selection rules](REPEATED_DEVELOPMENT.md).
- Check the [source manifests](../reports/data/) against the [documented file pins](../DATASET_INSTRUCTIONS.md).

## What remains restricted

The [recorded permission](DATA_GOVERNANCE.md) requires a live private-repository
check. While this repository is public, benchmark acquisition, processing,
training and evaluation are blocked. Keep local study reports, charts,
checkpoints and benchmark records out of public commits. The upstream
derived-bundle licenses remain unresolved.

## Limits of the evidence

The completed study used development validation. The independent tests
remained sealed. Fold 0 influenced design, and equivalent inputs can span
folds. The study cannot establish performance on unseen targets or compounds.
The [protocol notes](EXPERIMENT_PROTOCOL.md) explain why a paper replication
would require additional review. The [structural screen](STRUCTURAL_SCREEN.md)
is exploratory. No external grading or formal submission is implied.
