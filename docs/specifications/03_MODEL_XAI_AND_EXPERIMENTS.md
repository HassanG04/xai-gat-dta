# 03 — Model, explainability and experiment implementation

> Original project specification. See [current status](../PROJECT_STATUS.md) and the [tested setup](../TRAINING_EXECUTION_GUIDE.md) for the delivered workflow.

## Research question

Can an edge-aware GATv2 regressor with a multiscale protein CNN predict affinity competitively while producing stable explanations consistent with experimentally mapped contacts?

## Architecture

Each run starts from random initialization. All embeddings learn from the current training partition. External weights, transferred models, embedding caches and separate pretraining are prohibited.

- GraphDTA-GAT uses 78 atom features, graph attention and a fixed 1,000-position protein CNN.
- AttentionDTA-TCBB uses SMILES and protein CNNs, eight-head two-sided attention and learned embeddings.
- The proposed graph encoder uses 44 atom and 14 bond features, three four-head edge-aware layers and mean/max pooling. The trainable 128-dimensional residue embeddings feed parallel kernels of width 3, 5 and 7. Masked mean/max pooling excludes padding. The concatenated features enter a regression MLP with dropout 0.2 and a linear scalar output.

See [implementation](../MODEL_IMPLEMENTATION.md) and [protocol](../EXPERIMENT_PROTOCOL.md). Both datasets require matched comparisons and independent reporting. The planned ablations use a single width-5 CNN and a GCN drug encoder, changing one component at a time under the same development selection budget. Report unsuccessful runs too.

## Mandatory XAI (P4)

### 1. Faithful model attribution

Use Captum Integrated Gradients on continuous node feature inputs, holding the protein, graph topology and edge features fixed unless the attribution explicitly targets them. For discrete/one-hot features, document the reference vector and interpolation limitations. Keep the model in eval mode and calculate per-atom signed and absolute attribution aggregation consistently. Validate attribution completeness/convergence delta numerically; show positive vs negative effects and magnitude without conflating them. Document that results are conditional on the specific protein input. Preserve the RDKit atom index mapping in all visual outputs. A GAT attention plot may supplement but cannot replace a faithful attribution method.

Use grouped SHAP to explain predefined atom groups or chemically meaningful substructures using a documented background/reference and coalition masking policy. SHAP on latent dimensions alone does not justify atom-level explanations. Avoid graph edits that create invalid chemistry; use clearly defined feature masking, or validate every modified molecule. Run both attribution methods on predeclared examples for every model. Do not claim either method identifies exact causal chemical mechanisms.

- Captum: https://captum.ai/docs/attribution_algorithms
- Integrated Gradients paper: https://proceedings.mlr.press/v70/sundararajan17a.html
- SHAP paper: https://arxiv.org/abs/1705.07874 (published NeurIPS 2017; cite proceedings in final report).

### 2. Faithfulness and stability experiments

For a predeclared held-out subset, compare the magnitude of prediction changes after masking top-k attributed atoms/features versus randomly selected and bottom-k atoms/features, using a consistent masking strategy. Report sample sizes, k rule, random repeats, signed effects where useful, and uncertainty. Conduct an attribution sanity check under model-weight randomization, and report stability across predeclared training seeds. Use pair-level attribution results without selecting only attractive examples. Do not optimize the model or choose the explanation method using final test results; tune any explanation hyperparameters on development examples or an independent validation set.

### 3. Biological validation against known drug targets

Approved sources:

| Source | Use |
|---|---|
| RCSB PDB, https://www.rcsb.org/ | Experimentally determined protein–ligand structures |
| UniProt, https://www.uniprot.org/ | Protein identity, sequence and binding-site annotations |
| ChEMBL, https://www.ebi.ac.uk/chembl/ | Known drug-target relationships and experimental bioactivity |
| PLIP, https://doi.org/10.1093/nar/gkv315 | Peer-reviewed extraction of contacts from structures; https://github.com/pharmai/plip |

Define the structural validation protocol before inspecting final attribution results. Match exact parent compound identity (prefer canonical structure/InChIKey with stereo, salt/tautomer policy recorded) and protein accession/sequence or mapped kinase domain with explicit identity, coverage and construct/mutation criteria. Prefer exact ligand and target matches; do not silently equate analogs, mutants, cofactors or homologs. If domain-only structures are included, report them separately with alignment details. Specify experimentally solved structures, documented quality/resolution criteria when applicable, chain, ligand identifier and selection rule for multiple complexes. Keep all matching eligible pairs or use a reproducible predeclared subset. Never treat predicted structures as experimentally established contacts.

Use PLIP to extract ligand atoms in known protein contacts and map structure atom identifiers back to the RDKit molecular graph (handle symmetry with a deterministic mapping or equivalence classes). Audit match confidence and failures. Quantify top-k overlap, precision/recall, enrichment over random attribution and confidence intervals where supported by sample size. Include sample count and denominator, structural-match coverage, contact type, source accession and limitations. ChEMBL/UniProt corroboration of a known target is supportive evidence but not ground truth for atom importance. PDB/PLIP contact overlap is a plausibility check, not proof that contacting atoms determine affinity or that all important atoms are contacts. Predefine a target sample size after feasibility screening on development data; if coverage is insufficient, report that as a blocker and request instructor approval for a revised biological validation design, rather than claiming compliance.

Required artifacts: attribution maps, faithfulness statistics, structural validation table with accession/chain/ligand IDs, coverage and aggregate results, exact scripts and citations. No unverified medicinal or patient-care claims. This is a research prototype only.

## Experiment acceptance (P2–P4)

- Both baselines actually trained and evaluated; no comparisons on incompatible test samples.
- Primary result table includes MSE, RMSE, CI and seed variability. Include published historical numbers separately if verified.
- XAI demonstrably connected to model output and quantitatively assessed against biological evidence.
- All deviations, failures, data availability, compute limits, and reproducibility instructions documented.
