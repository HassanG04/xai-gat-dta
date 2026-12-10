# Setting 1 evaluation protocol

P0/P1 perform no fitting. The test partition is accessed only during benchmark identity and structural integrity checks and isolated storage. Development EDA uses only development labels. Future model loaders must use the development table during tuning.

P2 will implement DeepDTA and GraphDTA after governance and peer review. Train on four development folds and validate on the fifth, rotating through all five. Freeze model variant, seeds, hyperparameters and refit epoch policy using mean development MSE before test use. Record configuration, fold hashes, code revision and device per run. Report MSE, RMSE and concordance index on original target scales and identical test rows. Reference and rerun results require separate tables.

At the pinned GraphDTA commit, `training.py` predicts against `test_loader` and saves weights when test MSE improves. `training_validation.py` selects on validation MSE and also evaluates test during training. The planned clean rerun keeps final test access separate. Obtain instructor agreement for this protocol difference. Architecture and CI tie-handling verification belong to P2. The project specification describes subsequent GATv2, frozen ESM-2 and attribution experiments.
