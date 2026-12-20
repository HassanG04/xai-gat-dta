# XAI-GAT-DTA

Predict continuous drug–target affinity from molecular structure and amino acid sequence. All three regressors learn from scratch. The study compares the proposed multiscale CNN and GATv2 model with local adaptations of GraphDTA-GAT and AttentionDTA.

Start with the [study report](reports/FINAL_EXPERIMENTAL_REPORT.md) and
[review guide](SUBMISSION_README.md). For a review without benchmark access,
use the [CPU setup](docs/TRAINING_EXECUTION_GUIDE.md) and synthetic tests.
The [dataset guide](DATASET_INSTRUCTIONS.md) documents the authorized local workflow.

See the [development status](docs/PROJECT_STATUS.md), [GPU restart instructions](docs/TRAINING_EXECUTION_GUIDE.md) and [error analysis](docs/DEVELOPMENT_DIAGNOSTICS.md). All revised benchmark scores so far are exploratory validation results.

The [five-fold study](docs/REPEATED_DEVELOPMENT.md) uses the improved
GATv2-CNN and both baselines on the same development folds for each seed.
All 90 fits passed verification. The [validation results and paper comparisons](docs/DEVELOPMENT_RESULTS.md)
show that AttentionDTA had the lowest RMSE on both datasets, followed by GATv2-CNN.
The independent benchmark tests remain sealed.

The [explanation and structural results](docs/EXPLANATION_RESULTS.md)
cover Integrated Gradients, grouped SHAP, masking, randomized controls and
contact overlap. The ten attribution examples and two eligible structures
limit biological interpretation. Per-case images and the presentation
containing them stay on the authorized local machine.

## Run the notebook

Download [XAI_GAT_DTA_Regression.ipynb](notebooks/XAI_GAT_DTA_Regression.ipynb) and open the file in Colab. Leave the synthetic setting selected and choose **Run all** in a fresh CPU runtime. The notebook contains its demonstration code and installs missing dependencies. It runs five validation folds, refits, evaluates an independent synthetic holdout and renders nine attribution plots. Synthetic outputs have no biological meaning.

Use local Jupyter for benchmark work. Keep benchmark files and weights off hosted services. Read the [local guide](docs/TRAINING_EXECUTION_GUIDE.md) and [private authorization](docs/DATA_GOVERNANCE.md) first. The upstream licensing of the derived bundles remains unresolved.

## Models

| Regressor | Drug input | Protein input | Evaluation |
|---|---|---|---|
| [GraphDTA-GAT](https://doi.org/10.1093/bioinformatics/btaa921) | 78-feature atom graph | Fixed-length CNN | Setting 1 |
| [AttentionDTA](https://doi.org/10.1109/TCBB.2022.3170365) | SMILES CNN | Sequence CNN | Setting 1 development folds |
| GATv2-CNN | Edge-aware graph | Learned residues and three convolution widths | Setting 1 development folds |

~~~mermaid
flowchart LR
  S[SMILES] --> R[RDKit graph] --> G[Three GATv2 layers] --> P[Mean and max]
  A[Amino acids] --> E[Learned embeddings] --> C[CNN widths 3, 5, 7] --> M[Masked mean and max]
  P --> F[Concatenation]
  M --> F
  F --> H[Regression MLP] --> Y[Affinity]
  Y --> X[Integrated Gradients and grouped SHAP]
~~~

## Evidence and limits

| Setting 1 audit | Development | Test | Shared structure–sequence keys | Conflicting development keys |
|---|---:|---:|---:|---:|
| [DAVIS](reports/data/davis_processed_verification.json) | 25,046 | 5,010 | 577 | 450 |
| [KIBA](reports/data/kiba_processed_verification.json) | 98,545 | 19,709 | 139 | 213 |

These counts describe distinct input keys. The original sample ordinals and ID pairs are disjoint. Equal structures and sequences under different IDs can make prediction easier. Preserve the reference splits and report this limitation with the metrics. The KIBA SMILES and sequence length limits used in AttentionDTA also collapse 133 distinct input groups in the Setting 1 diagnostic. The TCBB experiment requires its own overlap audit.

The revised study reports development validation only. Earlier experiment reports are historical and excluded. See the [protocol](docs/EXPERIMENT_PROTOCOL.md), [model details](docs/AI_IMPLEMENTATION.md), [data dictionary](data/README.md), [handoff](docs/AI_ENGINEER_HANDOFF.md) and [submission requirements](04_TEAM_AND_SUBMISSION.md).
