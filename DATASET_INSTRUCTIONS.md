# Reconstructing the private benchmarks

**These commands are disabled while the repository is public.** For a runnable example, use the [synthetic notebook](README.md#quick-start).

Use the [private authorization record](docs/DATA_GOVERNANCE.md) and the [local setup guide](docs/TRAINING_EXECUTION_GUIDE.md). Run the authenticated checks before access. Obtain permission separately for any scope outside the existing private project. No benchmark records, individual maps or model weights belong in the source package.

The source papers are [Davis et al.](https://doi.org/10.1038/nbt.1990), [Tang et al.](https://doi.org/10.1021/ci400709d), [DeepDTA](https://doi.org/10.1093/bioinformatics/bty593) and [GraphDTA](https://doi.org/10.1093/bioinformatics/btaa921). The two pinned GitHub trees contain byte-identical benchmark files. Their individual [manifest records](reports/data/) include canonical URLs, byte counts and Git blob identifiers.

- [DeepDTA files at a546a8433a6822e958f36171c4356ad6f414d623](https://github.com/hkmztrk/DeepDTA/tree/a546a8433a6822e958f36171c4356ad6f414d623/data)
- [GraphDTA files at 6162245c6776684b391d30610850fe7077478435](https://github.com/thinng/GraphDTA/tree/6162245c6776684b391d30610850fe7077478435/data)

Use an empty private data directory for a new acquisition. Skip bootstrap when rechecking existing exports. The verification script reconstructs the exports in temporary storage. Use the correct environment from the local guide.

~~~sh
python scripts/bootstrap_data.py --dataset all
python scripts/audit_splits.py --dataset all
python scripts/preprocess_data.py --dataset all
python scripts/run_eda.py --dataset all
python scripts/verify_processed_benchmark.py
~~~

## Expected files

| Dataset | Raw path within each source | SHA-256 |
|---|---|---|
| davis | Y | 9855c4f234ec6dd18295b0e0cd6ee54214cafa908c6eb1d447b47d454fc0294a |
| davis | folds/test_fold_setting1.txt | c97589fa2fae318b01870854af0ab6fdd155dd38524cc6ac1d0319418ac6d568 |
| davis | folds/train_fold_setting1.txt | bb7a63b2178c40a4e2417bc701b95511407787fa5eabb6a43a695fe6bd722f56 |
| davis | ligands_can.txt | 141094d99510a52091d2ea1b05be7c1f66b2c5fcaeeeb261eaf4cbf2128bde6d |
| davis | proteins.txt | 187cedeee10cd3b58af915a2861a5ed0c4ff42a2d728f4dea5e0b47e3d75b291 |
| kiba | Y | 53857b84218ba3d60293c70ab79e2abd83d615d06218c73c150f6dfb4c7134a6 |
| kiba | folds/test_fold_setting1.txt | 92801eec2caddf950235c6c6a46d999d2eeeaa6d35cbeffd68c72a5cf54b208d |
| kiba | folds/train_fold_setting1.txt | da74eeeb2c3e7d52a2fd6daac0dc105bba097c222337230eec69d9fd7e1c301e |
| kiba | ligands_can.txt | a95797abaf31b17bd2471dbf3e3476f588d5a79797903cc156528f66e55c963b |
| kiba | proteins.txt | 2ba9dbc2959d88b0740aaf28828c4c611c2dbd1c2019547eb2ec1c3daa192604 |

## Processed columns and units

Under data/processed/v1 each dataset has drugs.csv (identifier and SMILES), targets.csv (identifier and sequence), affinity_raw.npy (untransformed matrix), development.csv and test.csv. Each interaction carries its original sample ordinal, matrix coordinates, drug and target IDs, split, development fold where applicable, raw and modeled affinity. DAVIS uses 9 minus the base-10 logarithm of nanomolar dissociation constants. KIBA retains observed values and ignores missing entries. Preserve all original aliases.

The verification script writes processed digests and equivalent-input diagnostics to local `reports/data/<dataset>_processed_verification.json` files. See the [data dictionary](data/README.md) for the export layout.
