# Regression implementation

The factory accepts graphdta-gat, attentiondta and gatv2. Each forward pass returns one real value per sample. No model accepts a checkpoint for initialization. Training uses mean squared error, gradient norm clipping at 5 and validation-only early stopping. The optimizer for GraphDTA is Adam. Both other models use AdamW. The TCBB learning rate is 0.00005 with weight decay 0.0001 on non-bias parameters. Other defaults use 0.0005.

The GraphDTA port retains the authors’ length-as-channel protein convolution. AttentionDTA preserves the upstream 100-character SMILES and 1,200-residue cutoffs, alphabet indices, convolution widths, two-sided attention layout and head layers. The local implementation zeros padding embeddings, runs on CPU or GPU, and uses the project training budget. Those implementation decisions, the original data order and the different evaluation protocols matter for reproduction.

The [proposed model](specifications/03_MODEL_XAI_AND_EXPERIMENTS.md) accepts variable length proteins. Its convolution inputs are masked before filtering and again before pooling. No sequence is truncated in this path.

## Explanation contract

Each model exposes a continuous forward pass for Captum. Integrated Gradients and permutation SHAP use a zero feature reference. For graph regressors the topology stays fixed. Atom indices map back to the original SMILES. Directed bond contributions are summed for a chemical bond. The sequence baseline attributes characters, sums complete atom spans and keeps syntax contributions separate. Check the reported coverage and partial or unobserved atoms before interpreting the plot.

The estimator averages marginal changes along complete sampled group orders. Groups cover RDKit BRICS fragments with single-atom groups when no cut exists, bond features where present, SMILES syntax and sequence windows. Two permutation seeds assess sampling stability. The masking check compares the highest and lowest absolute fifth of the groups with a random subset of the same size. Check completeness residuals and repeat across training seeds. A numerical diagnostic alone cannot validate biology.

## Structural evidence

Supply a reviewed JSON record per case with drug_id, target_id, exact smiles, sequence_sha256, pdb, chain, ligand, uniprot, mapping_evidence and contacts. Each contact contains a one-based position in the supplied sequence and its one-letter residue. Independently confirm ligand identity, construct, chain and alignment against [RCSB PDB](https://www.rcsb.org/) and [UniProt](https://www.uniprot.org/) before preparing this record. Include the source links, mapping method and contact definition in mapping_evidence. Keep this record local.

The validator checks identity and residue correspondence and measures top-ten absolute attribution overlap, recall and expected hits for uniform sampling. Contacts beyond truncation remain in the recall denominator. Report mapping failures and coverage. Do not infer causality from these plots.
