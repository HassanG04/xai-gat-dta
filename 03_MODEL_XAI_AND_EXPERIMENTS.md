# 03 — Model, explainability and experiment implementation

## Research question

Can a lightweight molecular graph attention network combined with frozen pretrained protein sequence embeddings improve or preserve drug-target affinity prediction while producing faithful, biologically meaningful atom-level explanations?

An improvement is a hypothesis, not an expected result to fabricate. A negative result with rigorous evaluation is acceptable. Existing GAT + protein language model combinations may limit novelty; conduct a targeted literature review before asserting originality. Our proposed emphasis is quantitative biological attribution validation, generalization and clean benchmarking.

## Proposed architecture: XAI-GAT-DTA

1. Drug: parse SMILES with RDKit. One atom per node, bidirectional bond edges. Include atom element, formal charge, aromaticity, degree, hybridization, hydrogen count, chirality and other documented features; preserve atom-to-RDKit index mapping. Include bond type, conjugation, ring and stereochemistry features when using edge-aware GATv2. Validate unknown categories and graph batching.
2. Protein: frozen `facebook/esm2_t6_8M_UR50D` (320-dimensional token representation) as default; `facebook/esm2_t12_35M_UR50D` (480-dimensional) only as a separately declared configuration. Use Transformers or the official fair-esm interface, pin checkpoint revision, no fine-tuning. Run eval/no-grad. Mean-pool valid residue embeddings, excluding padding and special tokens; explicitly handle long sequences with documented deterministic chunking or truncation, measure coverage, and do not drop samples. Cache by sequence hash + model revision + pooling/chunk policy. No affinity labels used for embedding generation. Frozen pretraining may have seen protein sequences; distinguish unsupervised pretraining from supervised test leakage and disclose it in cold-target claims.
3. Drug encoder: two or three GATv2 layers (e.g., 64 hidden units, 4 heads; initial settings, not optimized claims), nonlinear activation, dropout and global pooling. Verify dimensions and edge attributes. Prefer simple mean or mean+max pooling, retain node features for attribution. Protein encoder: trainable small projection. Fusion: concatenate vectors and use a compact MLP with scalar linear output. Optional target-conditioned cross-attention only as a later ablation, not required.
4. Objective: MSE; AdamW as initial optimizer, validation-only learning rate/dropout/epoch selection. Track trainable parameters, CPU/GPU runtime and memory. No sigmoid on the regression head. Use device-agnostic code.

Official ESM source: https://github.com/facebookresearch/esm  
Protein language model paper: Lin et al., Science (2023), https://doi.org/10.1126/science.ade2574  
GATv2 reference: Brody et al., ICLR (2022), https://openreview.net/forum?id=F72ximsx7C1  
RDKit: https://www.rdkit.org/  
PyTorch Geometric: https://pytorch-geometric.readthedocs.io/

## Required experiments (P2–P3)

- DeepDTA and GraphDTA on both benchmark datasets, same original sample membership and clean validation policy.
- GATv2 + ESM-2 on both datasets. Record actual results including failures.
- Ablation A: proposed drug encoder + standard CNN protein encoder (isolates ESM contribution).
- Ablation B: simpler GIN/GCN + frozen ESM-2 (isolates GATv2 contribution). Keep the fusion head and budget comparable when possible.
- Supplemental cold-drug and cold-target tests only after the primary protocol is frozen. Use group-disjoint splits based on canonical structures/sequence identity as appropriate, deterministic seed, and report exact group overlap checks. If comparing baselines on these splits, retrain all models using the same supplementary partitions. Do not compare cold-start metrics directly to random-pair published metrics. These experiments are optional if time is short; both baselines, both primary datasets and biological XAI remain priority.

Use the interfaces below as a target for implementation, not as working commands before scripts exist. Store all hyperparameters in YAML. `--protocol setting1-clean` is the documented shared protocol; distinguish development runs from final test runs.

```bash
python scripts/run_baseline.py --model deepdta --dataset davis --protocol setting1-clean --seed 42
python scripts/run_baseline.py --model graphdta --dataset davis --protocol setting1-clean --seed 42
python scripts/train_proposed.py --dataset davis --protocol setting1-clean --seed 42
python scripts/evaluate.py --run-id ACTUAL_RUN_ID --split test
python scripts/run_xai.py --run-id ACTUAL_RUN_ID --split test
python scripts/validate_biology.py --run-id ACTUAL_RUN_ID
```

Adapt names coherently in README and tests if necessary. Repeat on KIBA and all predeclared seeds. Seal configuration before evaluating test. The final test command must refuse unfrozen configurations and must not perform model selection. Store metric records, artifact hashes and git revision. Unit tests cover batch shapes, backward pass, known numerical metric examples, deterministic synthetic data, and data leakage safeguards. Smoke tests use tiny synthetic inputs explicitly labeled synthetic, never reported as biomedical results.

## Mandatory XAI (P4)

### 1. Faithful model attribution

Use Captum Integrated Gradients on continuous node feature inputs, holding the protein, graph topology and edge features fixed unless the attribution explicitly targets them. For discrete/one-hot features, document the reference vector and interpolation limitations. Keep the model in eval mode and calculate per-atom signed and absolute attribution aggregation consistently. Validate attribution completeness/convergence delta numerically; show positive vs negative effects and magnitude without conflating them. Document that results are conditional on the specific protein input. Preserve the RDKit atom index mapping in all visual outputs. A GAT attention plot may supplement but cannot replace a faithful attribution method.

Grouped SHAP is desirable if computationally practical: explain predefined atom groups or chemically meaningful substructures using a documented background/reference and coalition masking policy. SHAP on latent dimensions alone does not justify atom-level explanations. Avoid graph edits that create invalid chemistry; use clearly defined feature masking, or validate every modified molecule. If SHAP is deferred, report this transparently; the course requires an interpretability layer, and Integrated Gradients is the primary one. Do not claim either method identifies exact causal chemical mechanisms.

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
