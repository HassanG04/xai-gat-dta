# Matched regression experiments

Use seeds 42, 123 and 2026 for independent supervised fits. Keep DAVIS pKd and KIBA scores separate. RMSE is the course metric. Retain MSE and concordance for GraphDTA, plus MAE and R² for the TCBB author-code comparison. Concordance excludes tied observations and gives half credit to tied predictions. When variance is zero, R² is undefined. Verify exact article tables and report each reproduction difference before quoting a published score.

## Setting 1

[GraphDTA](https://github.com/thinng/GraphDTA) uses the DeepDTA benchmark files. Train on four development folds, hold the fifth for validation and rotate. For each seed and model, refit from scratch on all five with the median selected epoch. Freeze the settings and checkpoint digest before a single final test. Preserve the ordered split hashes. The original script may use test MSE for selection. The project excludes this behavior and requires instructor agreement for that difference.

## TCBB

[The authors’ implementation](https://github.com/zhaoqichang/AttentionDTA_TCBB/blob/main/AttentionDTA_main.py) shuffles the original file order with NumPy seed 4321, uses five outer folds with the remainder in the last and takes 20 percent of the remaining pool for validation. Its inner split consumes global PyTorch RNG state. Matching the integer seed alone cannot establish the published memberships.

The TCBB runner is blocked until a reviewer verifies the authority, dataset identity, order and five validation sets. It pairs GATv2 with AttentionDTA only. Keep data preparation isolated, fix hyperparameters and lock the Setting 1 study before starting an alternate partition experiment. No predictions or selection information cross protocols. The TCBB runner seals all 30 selected checkpoints per dataset before any outer test evaluation. Never pool the two protocols in a ranking.

For a reviewed one-to-one mapping use artifacts/tcbb/DATASET/mapping.json with order (sample ordinals in TCBB file order), validation (five lists of sample ordinals), permission_reference, reviewer, source_revision, membership_verified and order_sha256 (SHA-256 over little-endian int64 ordinals). The reviewed dataset configuration must record tcbb_review.mapping_sha256 for the full JSON bytes and tcbb_review.local_nested_cv_authorized. If membership differs, stop and obtain a separate dataset determination. Never substitute an inferred order or a synthetic split.

## Integrity and reporting

The original ID pairs are disjoint. Exact canonical structure plus sequence matches can still cross split boundaries. The audit counts shared keys and conflicting development labels. Report those limits and avoid claims about unseen compounds or proteins. Do not alter primary benchmark memberships. For supplementary sensitivity checks group equivalent inputs within development only.

Record the Git revision, configuration, fold digests, seeds, device and runtime. Use separate reference and measured result tables. Include uncertainty across seeds and all failed runs. Predeclare XAI cases and mapping criteria before viewing test predictions.
