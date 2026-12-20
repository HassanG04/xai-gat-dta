# Matched five-fold development study

The 90 independent fits started on 16 December 2026 at revision `9c458d7`.
The fixed DAVIS and KIBA test partitions remain sealed. This study evaluates
the three regressors on matched Setting 1 development folds. It does not
reproduce the separate TCBB test protocol or establish independent test
performance.

## Decisions frozen before the run

| Item | Decision |
|---|---|
| Scope | DAVIS pKd and KIBA score, reported separately |
| Models | Improved GATv2-CNN (`readout-mean`), GraphDTA-GAT and AttentionDTA |
| Selection | Minimum validation MSE, first epoch in case of a tie |
| Budget | Up to 50 epochs, patience 8, batch size 32, gradient norm limit 5 |
| Initialization | Fresh weights and optimizer per cell, seeds 42, 123 and 2026 |
| Improved model | Dropout 0.2 immediately before the linear output, bias initialized from only the four training folds |
| Optimizers | GATv2 AdamW 0.0005, GraphDTA Adam 0.0005, AttentionDTA AdamW 0.00005 |
| Validation | Rotate folds 1, 2, 3, 4, 0 for each seed, using the four remaining folds to train |
| Reporting | Arithmetic fold mean per seed, then the mean and sample standard deviation across three seeds |

The same sample can affect architecture design and later development
evaluation. Fold 0 helped select the proposed configuration. The summary
therefore also reports folds 1–4 separately as a sensitivity analysis.
Those folds are still development data. Replaying seed 42 fold 0 does
not add an independent replicate. Duplicate representations remain in
the original folds. Avoid claims about novel compounds or unseen proteins.

## Earlier model selection

These are the best **single-fold** validation RMSE values from seed 42,
before this study. Each value comes from the minimum-MSE checkpoint. The
improved variant had the smallest error among the three proposed variants
on each dataset. AttentionDTA led on both. There is no post-fit correction
in this table.

| Model or variant | DAVIS | KIBA |
|---|---:|---:|
| GraphDTA-GAT | 0.5921 | 0.7613 |
| AttentionDTA | 0.4898 | 0.4404 |
| Original GATv2-CNN | 1.0482 | 2.4702 |
| Training-mean initialization | 0.5996 | 0.6203 |
| Final-layer dropout only | 0.5120 | 0.4553 |
| Both changes | 0.5085 | 0.4488 |

## Local operation

Use the [local setup](TRAINING_EXECUTION_GUIDE.md) with authenticated
GitHub CLI, the approved private account, and the pinned GPU environment.
The following command records the original invocation. Use a fresh path
for a new study. Do not start a second copy of a running job.

```powershell
.venv\gpu\Scripts\python.exe -u scripts/repeated_development.py --output artifacts/cv90-v1
```

After an interruption first verify that the original worker exited and
that there is no intentional PAUSE or STOP request. Append `--resume` to
the same invocation. Preserve the source files, config and data. The
runner checks the original manifest and checkpoint digests, skips verified
finished cells and restores partial optimizer, shuffle and RNG states.
An interrupted job can lose work since its last recovery write. CUDA
replay can have small numerical differences. Never hand-edit the receipts.
The dashboard is `artifacts/cv90-v1/index.html`. A stale timestamp alone
cannot establish that the worker has stopped.

The runner authorizes every fold read and checks development hashes and
membership. It never requests a test partition or reads an affinity matrix.
Each group of six jobs shares the GPU in turns. `completed.json` contains
verified finished cells. The study writes `summary.json` only after all
90 histories and checkpoints pass verification. Use the same command with
`--check` and a separate destination for invented CPU examples only.

Once all fits finish, run `python scripts/report_repeated_cv.py artifacts/cv90-v1`
to recheck the checkpoint hashes, fold assignments, scores and aggregate
file before writing `development-results.md` locally. Review this aggregate
and the study limitations before including it in the private repository.

## Attribution plan

For each dataset and validation fold, take the row with the lowest
sample index regardless of outcome. Evaluate that same row for all
three seeds and models using that fold's selected checkpoint. The ten
distinct examples yield 90 trained-model explanations and 90 matched
random-initialization controls. Use 128 Integrated Gradients steps,
32-residue windows, two independent sets of 16 permutation paths,
zero-feature references and the original molecular topology.

Report completeness residuals and the absolute prediction changes after
masking the highest, lowest and one randomly drawn fifth of groups.
Compare signed atom, residue and grouped attribution vectors with cosine
similarity across training seeds and with randomly initialized models.
Zero-norm vectors have undefined similarity. One random draw per case and
the small example count limit inference. Retain unfavorable results.
These cases are distinct from the [structural screen](STRUCTURAL_SCREEN.md).

```powershell
.venv\Scripts\python.exe scripts/cv_explanations.py --study artifacts/cv90-v1 --output artifacts/cv90-explanations-v1
```

Use the CPU environment after all 90 jobs finish. The optional `--pilot`
mode instead reads the earlier six seed 42 fold 0 checkpoints. All case
identities, maps, raw arrays, labels and weights remain local. Only
aggregate reports may be shared in the verified private repository.
