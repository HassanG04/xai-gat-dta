# XAI-GAT-DTA submission guide

**Explainable Drug-Target Interaction**

Hassan Gebril and Mahmoud Maher El-Said · 20 December 2026

The [study report](reports/FINAL_EXPERIMENTAL_REPORT.md) summarizes the
five-fold development comparison. The [private repository](https://github.com/HassanG04/xai-gat-dta)
hosts [PR #4](https://github.com/HassanG04/xai-gat-dta/pull/4). A repository
collaborator can review the commit there. The local package includes a
source snapshot for offline review. Its revision file identifies the exact
source commit. The training revision was `9c458d76a94fd5ec289c73f2a852daf9a78d3f63`.

## Review without retraining

1. Extract the source archive and open its root folder. Read the
   [results](docs/DEVELOPMENT_RESULTS.md) and [explanation checks](docs/EXPLANATION_RESULTS.md).
   The editable presentation and Word guide accompany the source.
2. Inspect the [models](src/xai_gat_dta/models/), [90-fit runner](scripts/repeated_development.py)
   and [selection rules](docs/REPEATED_DEVELOPMENT.md). The [source guide](README.md)
   links the architecture, data dictionary and diagnostics.
3. For a software check, create a Python 3.14 virtual environment and follow
   the [CPU installation steps](docs/TRAINING_EXECUTION_GUIDE.md#local-execution).
   Run the following from the source root. Tests use synthetic fixtures.

~~~sh
python -m pip check
python -m ruff check .
python -m pytest -q
~~~

The optional [notebook](notebooks/XAI_GAT_DTA_Regression.ipynb) demonstrates
the workflow on synthetic inputs. Its results have no benchmark interpretation.
The archive excludes weights, records and private explanation maps. Review
the [dataset instructions](DATASET_INSTRUCTIONS.md) and [authorization](docs/DATA_GOVERNANCE.md)
before any private access. Only the authorized local study directory can
support checkpoint replay. No benchmark acquisition is needed for code review.
Synthetic checks run without Git. For real experiments use the authorized
Git checkout with the correct source revision. The study hashes its runners,
so preserve the training revision when reproducing the original environment.

## How to interpret the submission

- The study covers two datasets, three scratch regressors, five validation
  folds and three seeds. Validation selected the checkpoints. The independent
  tests remain sealed.
- The dropout and bias pilot informed design. Full single-width and GCN
  benchmark ablations, final refits and independent testing would require
  more training.
- Instructor acceptance of the adapted evaluation remains unconfirmed.
  Reproducing AttentionDTA's separate TCBB protocol requires permission,
  verified row order and independently reviewed validation memberships.
- Structural checks cover two DAVIS examples. A second reviewer still needs
  to verify the contact mapping. No exact KIBA match qualified.
- The [contribution record](docs/CONTRIBUTIONS.md) distinguishes automated
  verification from human review. The teammate should check split isolation,
  results, clean setup and disclosure of limitations before approving PR #4.

## Delivery boundary

This package is for private review. The project record permits aggregate
reporting in the verified private repository. It grants no broader cloud
upload or publication rights. Keep the ZIP local until the intended delivery
channel is authorized. The upstream derived-bundle terms remain unresolved
in [issue #1](https://github.com/HassanG04/xai-gat-dta/issues/1). Confirm
instructor access before relying on a private link. Reserve a release tag for
a reviewed revision. This package records no approval or submission.
