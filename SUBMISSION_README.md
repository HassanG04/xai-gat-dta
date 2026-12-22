# Explainable Drug-Target Interaction

**XAI-GAT-DTA** by Hassan Gebril and Mahmoud Maher El-Said

## Review the project without benchmark access

1. Open the [architecture comparison](README.md#architecture). Follow each model link to see how a drug and a protein produce one continuous prediction.
2. Run the [self-contained Colab notebook](notebooks/XAI_GAT_DTA_Regression.ipynb) with the [synthetic quick start](README.md#quick-start). Upload only the notebook. Its example scores and maps demonstrate software behavior.
3. Read the [fold and checkpoint rules](docs/REPEATED_DEVELOPMENT.md) alongside the [study runner](scripts/repeated_development.py). Discuss how using fold 0 during design affects interpretation and why the fixed tests remain sealed.
4. Compare the [explanation methods](README.md#explainability) and [structural screening rules](docs/STRUCTURAL_SCREEN.md). A prediction changing after masking a feature does not prove a biological mechanism.
5. Follow the [CPU verification steps](README.md#quick-start) to check the source locally. The tests use synthetic fixtures.

## Scope of the submission

[PR #4](https://github.com/HassanG04/xai-gat-dta/pull/4) merged at
`0b254da`, the commit tagged `v1.0-submission`. The development runs used
revision `9c458d7`. The tag identifies a historical snapshot. This guide
covers the cleaned source tree.

The presentation, study reports and supporting figures belong to the
separate local review package. The [permission record](docs/DATA_GOVERNANCE.md)
restricts benchmark use and sharing. Keep these materials off hosted
notebooks and public repositories. The [project status](docs/PROJECT_STATUS.md)
summarizes the limits of the evaluation.
