# AI engineering handoff

Begin with the [notebook](../notebooks/XAI_GAT_DTA_Regression.ipynb) in synthetic mode. The [local guide](TRAINING_EXECUTION_GUIDE.md) covers setup and the separate audit, development, refit and test commands. Read the [model contract](AI_IMPLEMENTATION.md) and [experiment protocol](EXPERIMENT_PROTOCOL.md) before benchmarking.

Both datasets passed private source, processed-export and development input checks. Original Setting 1 folds include equivalent inputs across partitions. Do not remove or resplit them. The earlier study is excluded. New development runs must start from scratch.

The [study report](../reports/FINAL_EXPERIMENTAL_REPORT.md) records the completed
90 fits, across-seed stability analysis and structural screen. The local
presentation and package cover development validation. See the
[review guide](../SUBMISSION_README.md) for outstanding peer review,
protocol approvals and experiments outside this scope.
