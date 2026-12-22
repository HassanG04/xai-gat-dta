> Historical project record from revision 452f505. All earlier experiments are excluded from the scratch regression comparison. See [current status](../docs/PROJECT_STATUS.md).

# XAI-GAT-DTA historical experiments at 452f505

> **Execution status: incomplete.** This report records only artifacts and runs that completed. The full four-way experiment matrix, final refits, fixed-test evaluations, and trained-model explainability have not completed. Pilot metrics below are development-fold diagnostics, not independent test results or evidence of comparative superiority.

## Abstract

This project implements a GraphDTA-GAT affinity-regression baseline and a proposed edge-aware GATv2 model paired with frozen ESM-2 residue embeddings. Dataset integrity checks and synthetic engineering validation have completed. Four three-epoch development pilots completed, and DAVIS GraphDTA-GAT completed its five-fold development-validation run. The remaining full cross-validation matrix and all final test and explainability stages were not run to completion. Measured GPU runtimes show that completing the unchanged protocol for all model/dataset combinations exceeds the available execution window. No benchmark test metrics or biological conclusions are reported here.

## Introduction and research problem

Drug-target affinity (DTA) prediction estimates a continuous binding-affinity label from a small-molecule representation and a protein representation. This repository evaluates a reproduced GraphDTA-GAT-style baseline against a distinct edge-aware GATv2 architecture that uses frozen ESM-2 protein representations. Molecular and protein attribution methods are implemented in code, but code availability alone is not evidence that explanations are faithful or biologically validated.

## Objectives and scope

1. Preserve the pinned DAVIS and KIBA benchmark inputs and Setting 1 partitions.
2. Compare a GraphDTA-GAT baseline and the proposed GATv2 + ESM-2 model using matched development folds.
3. Select checkpoints using development validation only and reserve the fixed test partition for a single frozen evaluation.
4. Generate local atom-, bond-, and residue-level explanations only after training and evaluation are complete.

DeepDTA is **not implemented as a model**. It is referenced as an upstream data source. No superiority claim is made for GATv2 or ESM-2.

## Related work

- DeepDTA introduced CNN-based encoding of SMILES strings and protein sequences for affinity prediction [Öztürk et al., 2018](https://doi.org/10.1093/bioinformatics/bty593).
- GraphDTA investigated graph neural networks for compounds with a protein sequence encoder [Nguyen et al., 2021](https://doi.org/10.1093/bioinformatics/btaa921).
- ESM-2 is a family of protein language models [Lin et al., 2023](https://doi.org/10.1126/science.ade2574).
- The exact upstream source revisions used for benchmark bundles are recorded in [`configs/benchmarks.json`](../configs/benchmarks.json).

## Dataset provenance, authorization, and preprocessing

DAVIS and KIBA are reported independently because their targets use different scales. DAVIS is transformed to pKd as specified by the project pipeline; KIBA uses its original score. Missing matrix cells remain unobserved, not negative interactions. The verification summaries and pinned bundle manifests are in [`reports/data/`](data/).

Recorded permission is limited to private-repository use for local training, local development validation, fixed-test evaluation, and upload of aggregate results while `HassanG04/xai-gat-dta` remains private. No raw or processed benchmark records, per-sample predictions, embedding caches, or weights are included in this report or intended for Git. The source/derived-bundle licensing uncertainties documented in [`reports/DATASET_PROVENANCE_AUTHORIZATION.md`](DATASET_PROVENANCE_AUTHORIZATION.md) remain unresolved; the recorded permission does not establish a general license.

Source pins preserved:

- DeepDTA: `a546a8433a6822e958f36171c4356ad6f414d623`
- GraphDTA: `6162245c6776684b391d30610850fe7077478435`

The existing verification artifacts report 30,056 observed DAVIS pairs and 118,254 observed KIBA pairs. Setting 1 development folds and the fixed test partition were checked for pairing and disjointness before training; the fixed test partition was not used for model selection. See the per-dataset verification JSON for file-level evidence.

## Molecular graph construction

The GraphDTA path uses the reference-compatible 78-dimensional atom representation and directed bond connectivity. The proposed path uses 44-dimensional atom features and 14-dimensional bond features, with both directions represented for each chemical bond. Atom ordering metadata is retained for explanation mapping. See [`docs/MODEL_IMPLEMENTATION.md`](../docs/MODEL_IMPLEMENTATION.md) and [`src/xai_gat_dta/features/molecular.py`](../src/xai_gat_dta/features/molecular.py) for the concrete schema and limitations.

## ESM-2 methodology

Protein embeddings use `facebook/esm2_t12_35M_UR50D`, pinned revision `dcbfb6f68520d5f0eacf3999b7ce707f546173f5`, layer 12, residue-level width 480, frozen inference, residue mean pooling, chunk size 1000, overlap 128, and configured inference batch size 2 with FP16 enabled on supported CUDA hardware. Synthetic checkpoint validation and cache reuse passed. Local extraction for unique authorized DAVIS/KIBA protein sequences completed and cached results were reused during the pilots and folds. Checkpoint weights and embedding caches remain local.

## Model architectures

### GraphDTA-GAT baseline

The baseline consumes GraphDTA-compatible molecular graphs and a protein-sequence representation through the repository's GraphDTA-GAT model, then fuses learned representations for scalar regression. Its implementation is in [`src/xai_gat_dta/models/graphdta.py`](../src/xai_gat_dta/models/graphdta.py). This implementation is a project reproduction; deviations from upstream training details are recorded in the implementation documentation.

### Proposed edge-aware GATv2

The proposed model consumes the 44D/14D molecular graph and frozen 480D ESM-2 residue embeddings with a protein mask. It applies edge-aware GATv2 graph encoding, graph readout, protein representation, fusion, and a regression head. Implementation: [`src/xai_gat_dta/models/gatv2_dta.py`](../src/xai_gat_dta/models/gatv2_dta.py). The architecture combines several changes; the experiments here do not isolate their individual effects.

## Mathematical methodology

For predictions \(\hat y_i\) and observed targets \(y_i\), training minimizes mean squared error:

\[
\mathrm{MSE}=\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2,\qquad
\mathrm{RMSE}=\sqrt{\mathrm{MSE}},\qquad
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|\hat y_i-y_i|.
\]

Concordance index counts correctly ordered target/prediction pairs under the implementation's tie policy. Pearson correlation measures linear association; Spearman correlation measures rank association. Correlation and CI are not error measures and are not interchangeable with MSE/RMSE/MAE.

## Experimental configuration and validation protocol

The frozen full configuration is [`configs/experiment_full.json`](../configs/experiment_full.json): seed 17, batch size 32, Adam, learning rate 0.0005, MSE, maximum 100 epochs, patience 15, CUDA, and frozen ESM-2 for GATv2. All pilot runs used the separate three-epoch configuration. Development CV trains on four folds and validates on the held-out fifth; all five rotations are required for a complete CV result. Final refit uses a development-fold epoch-selection policy. Test metrics may only be produced after that policy is frozen.

No final refit or fixed-test evaluation completed. The fixed test partition has therefore produced **no reported performance metrics**.

## Experimental results

### Three-epoch pilots

Each row below is the completed pilot's best validation checkpoint on its development fold 0. These short runs were used to validate data loading, forward/backward, finite loss and predictions, checkpoint creation/loading, and metric export. They are not comparable scientific estimates and are not independent test results.

| Dataset | Model | Best pilot epoch | MSE | RMSE | MAE | CI | Pearson | Spearman | Duration |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DAVIS | GraphDTA-GAT | 1 | 1.583359 | 1.258316 | 0.995097 | 0.716964 | 0.413085 | 0.405157 | 45.9 s |
| DAVIS | GATv2 + ESM-2 | 3 | 0.561429 | 0.749285 | 0.453065 | 0.771491 | 0.555412 | 0.503736 | 96.7 s |
| KIBA | GraphDTA-GAT | 2 | 2.799360 | 1.673129 | 1.491048 | 0.659710 | 0.386956 | 0.438344 | 189.7 s |
| KIBA | GATv2 + ESM-2 | 3 | 0.521451 | 0.722115 | 0.496719 | 0.684137 | 0.500345 | 0.498963 | 398.9 s |

### Completed five-fold development CV

Only DAVIS GraphDTA-GAT has a complete five-fold aggregate. Values are mean ± sample standard deviation across five development validation folds. The test partition was not used for selection.

| Dataset | Model | MSE | RMSE | MAE | CI | Pearson | Spearman | Median best epoch |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DAVIS | GraphDTA-GAT | 0.320614 ± 0.019424 | 0.566020 ± 0.017162 | 0.310531 ± 0.010544 | 0.849455 ± 0.004582 | 0.777181 ± 0.016062 | 0.630912 ± 0.007018 | 95 |

The source artifact is local `outputs/experiments/fullmatrix-20261215/davis/graphdta-gat/cv/cross_validation.json`; model weights and per-sample predictions are deliberately excluded from Git. Aggregate CV results may be published to the private repository under the recorded scope.

DAVIS GATv2 CV fold 0 completed in 3,224.96 seconds (53.75 minutes), with peak allocated GPU memory 489,996,288 bytes (~467 MiB) and peak reserved memory 1,694,498,816 bytes (~1.58 GiB). Its actual development-fold metrics are:

| Fold | Best epoch | MSE | RMSE | MAE | CI | Pearson | Spearman |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 98 | 0.245477 | 0.495457 | 0.280429 | 0.874444 | 0.834202 | 0.668666 |

This single fold is not a five-fold result. Fold 1 was interrupted twice. The first epoch-1 checkpoint is preserved at `fold_1_interrupted_epoch1_20261215`; a fresh retry was stopped at epoch 5. The latest partial checkpoint has validation MSE 0.543170 but no completed history or metric artifact; it is not counted as a completed fold. Folds 2–4 are missing.

Completed pilot and fold artifacts include epoch-level `history.json`, `run_metadata.json`, `validation_metrics.json`, and `loss_curves.png` in [`reports/experiment_results/fullmatrix-20261215/`](experiment_results/fullmatrix-20261215/). The complete DAVIS GraphDTA-GAT CV aggregate is included there as well. No prediction CSVs, checkpoints, datasets, ESM weights, or embedding caches are included in that report-results directory.

## Explainability methodology and results

Captum Integrated Gradients and grouped SHAP interfaces are implemented and previously passed synthetic smoke tests. This benchmark run did not execute explanations on a completed final GATv2 refit. Thus benchmark atom-, bond-, and residue-level explanation results, completeness measurements, stability measurements, and faithfulness measurements are **not available**. No attribution is interpreted as biological causality.

## Discussion

The completed DAVIS GraphDTA-GAT cross-validation demonstrates that the data, model, training, checkpoint selection, and metric aggregation path ran through all five specified development folds. Pilot values differ in target scale and short-run conditions and cannot support a model ranking. The partial GATv2 fold confirms a CUDA forward/backward training path but cannot establish cross-validation performance. Because KIBA is substantially slower, the measured epoch time predicts a large total workload under the unchanged configuration. The protocol was not shortened to fit the current execution window.

## Limitations

- Three of the four full model/dataset CV runs are missing; DAVIS GATv2 has one completed fold and an incomplete second fold.
- No refits, fixed-test evaluations, or benchmark explainability runs completed.
- Pilot metrics are development-only diagnostics and must not be presented as final results.
- No component ablations establish whether graph features, GATv2, ESM-2, or another change causes any observed difference.
- No significance tests or confidence intervals over independent seeds were performed.
- Derived benchmark-bundle license status remains unresolved; the project is restricted to private use under the recorded approval.
- DeepDTA is not implemented as a model.

## Conclusion

The engineering path and one benchmark's complete development CV are verified. The research experiment is **not complete**, and no independent test performance or trained-model XAI conclusions can be stated. Do not claim superiority for either architecture from the current evidence.

## Reproducibility instructions

Use the exact pinned local data and the gated runner documented in [`docs/TRAINING_EXECUTION_GUIDE.md`](../docs/TRAINING_EXECUTION_GUIDE.md). Do not stage datasets, ESM weights, embedding caches, checkpoints, or per-sample predictions. Reuse the run root `outputs/experiments/fullmatrix-20261215` and the runner's refusal-to-overwrite/completed-fold behavior when resuming. Before further benchmark access, verify that the exact GitHub repository is still private and let the existing authorization gate run. The repository's `reports/experiment_results/` directory contains only approved aggregate metrics, epoch-level training histories, run metadata, and learning-curve images; raw or processed benchmark records, model weights, embeddings, caches, and sample-level predictions remain local.

## Engineering verification

- `python -m pytest -q`: **110 passed**. An initial sandboxed invocation could not enumerate the user's Windows temporary directory; rerunning the same complete suite with access to the configured temp directory passed. No tests were deselected.
- `python -m ruff check .`: passed.
- `python -m pip check`: no broken requirements.
- `git diff --check`: passed.
- CUDA training and forward/backward were exercised by all four pilots and the completed/partial CV runs. The ESM checkpoint and cache validation details are recorded above.
- GPU pilot peaks (allocated/reserved) were approximately 118/160 MiB for DAVIS GraphDTA-GAT, 466/1,615 MiB for DAVIS GATv2, 118/134 MiB for KIBA GraphDTA-GAT, and 645/1,615 MiB for KIBA GATv2. The completed DAVIS GATv2 CV fold 0 peaked at 467/1,615 MiB. These are peak allocator readings, not total device utilization.

## References

1. Öztürk H, Özgür A, Ozkirimli E. DeepDTA: deep drug–target binding affinity prediction. *Bioinformatics*. 2018. https://doi.org/10.1093/bioinformatics/bty593
2. Nguyen T, Le H, Quinn TP, Nguyen T, Le TD, Venkatesh S. GraphDTA: predicting drug–target binding affinity with graph neural networks. *Bioinformatics*. 2021. https://doi.org/10.1093/bioinformatics/btaa921
3. Lin Z et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*. 2023. https://doi.org/10.1126/science.ade2574
4. Davis MI et al. Comprehensive analysis of kinase inhibitor selectivity. *Nature Biotechnology*. 2011. https://doi.org/10.1038/nbt.1990
5. Tang J et al. Making sense of large-scale kinase inhibitor bioactivity data sets: a comparative and integrative analysis. *Journal of Chemical Information and Modeling*. 2014. https://doi.org/10.1021/ci400709d
