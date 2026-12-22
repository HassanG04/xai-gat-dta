# 04 — Two-member workflow and Google Classroom submission

> Original project specification. See [current status](../PROJECT_STATUS.md) and the [tested setup](../TRAINING_EXECUTION_GUIDE.md) for the delivered workflow.

This document preserves the initial plan and rubric. The
[review guide](../../SUBMISSION_README.md) records what the team can demonstrate,
the remaining academic decisions and the restrictions on external delivery.

## Team structure

Names, GitHub usernames, deadlines, grading rubric beyond supplied requirements, and compute budget are not supplied. Use these roles provisionally and replace placeholders with confirmed details. Both members review each other's work and must be able to defend the scientific method.

| Workstream | Member A — data and benchmarking | Member B — model and explainability |
|---|---|---|
| P0 scaffold | Environment, Git/CI, provenance structure | Review layout, config and smoke tests |
| P1 datasets | Download, split audit, preprocessing, EDA | Independent audit and RDKit/token feasibility |
| P2 baselines | AttentionDTA implementation and split review | GraphDTA implementation/reproduction |
| P3 proposed model | Evaluation harness, ablations, reproducibility | GATv2 and multiscale CNN implementation and training |
| P4 XAI | PDB/UniProt/ChEMBL mapping and biological validation | Integrated Gradients, grouped SHAP, faithfulness |
| P5 final | Source package, data scripts, results and methodology slides | Architecture, XAI, results/limitations slides, joint rehearsal |

Use issues with a definition of done, feature branches and review by the other member. Record actual contributions, PRs, tests and experiment IDs in `docs/CONTRIBUTIONS.md`. Do not fabricate commit history or contribution percentages.

## Suggested 10-week roadmap (relative; adjust to real deadline)

| Week | Milestone | Exit gate |
|---|---|---|
| 1 | P0–P1 repository, verified dataset pipeline | Both split audits and EDA complete or documented blocker |
| 2–3 | P2 two baselines | Real reproduced validation results, frozen benchmark protocol |
| 4 | Molecular graph and protein feature pipeline | Tokenization, masked pooling and model shape tests |
| 5–6 | P3 proposed model and ablations | Reproducible training, final config frozen |
| 7 | P4 attribution and faithfulness | Quantitative model explanation checks |
| 8 | P4 structural validation | Matched PDB/PLIP evidence, coverage and limitations |
| 9 | Final evaluation and results | Clean test evaluation and reproducibility review |
| 10 | P5 packaging and slides | Clean-checkout test, submission review |

If time or compute is tight, reduce hyperparameter grid, cache deterministic graph inputs and defer optional cold-start experiments before dropping mandatory items. Any change to the two-dataset scope or published comparison protocol requires instructor approval. Do not cut biological validation or baseline reruns to make a demo.

## Google Classroom required deliverables

1. **Complete source code**: `.py` files and optional `.ipynb` notebooks, `requirements.txt`, configs, tests and README with setup/run commands. Prefer one ZIP of a clean tagged source checkout without `.git`, credentials, caches, model checkpoints or restricted raw data. Include exact commit hash and instructions to recreate results. If submitting repo link, ensure instructor access; a private link without access is not a complete submission.
2. **Cleaned/preprocessed dataset links or scripts**: provide official source links, immutable revisions/checksums, `scripts/bootstrap_data.py`, preprocessing, split audit, EDA commands, and a data dictionary. Provide data manifests and aggregate audit reports. Only include cleaned data files if redistribution is permitted and course expects them. No public cloud upload by default.
3. **Final presentation slides**: actual editable `.pptx` (PDF export optional), created near project completion using real experimental results. Do not fill slides with placeholder metrics or claim the final presentation is done before results exist.

Suggested bundle:

```text
XAI-GAT-DTA_Submission/
  xai-gat-dta_source.zip
  DATASET_INSTRUCTIONS.md
  XAI-GAT-DTA_Final_Presentation.pptx
  XAI-GAT-DTA_Final_Presentation.pdf   # optional
  SUBMISSION_README.md
```

`DATASET_INSTRUCTIONS.md` should identify citations, official links, access/license caveats, tested commands, expected files and exact checksums. `SUBMISSION_README.md` should include real member names, course info supplied by team, repo URL/access instructions, revision tag, entry points, and limitations. An optional report is useful only if requested; prioritize mandated deliverables. Google Classroom upload is a manual final step unless the team explicitly grants an appropriate authenticated workflow. Never claim to have submitted the assignment without confirmation.

## Final slides outline (10–12 slides, proposed)

1. Title, two team members and course.
2. Biomedical motivation and affinity regression problem.
3. Research question, contribution and limitations of existing methods.
4. Verified dataset provenance, sizes, and preprocessing.
5. Matched Setting 1 and TCBB comparisons, with leakage checks for each.
6. Proposed GATv2 + multiscale CNN architecture.
7. Experimental configuration and MSE/RMSE/CI definitions.
8. Actual results compared with reproduced baselines (published results separately labeled).
9. Ablation results and optional cold-start assessment if completed.
10. Atom attribution and faithfulness results.
11. PDB/PLIP biological validation, coverage and limitations.
12. Conclusion, references, repository link and future work.

## Final release checklist

- [ ] Dataset origin papers, source commits and license/use terms documented.
- [ ] DAVIS and KIBA counts, fold indices and GraphDTA/DeepDTA equality verified.
- [ ] Two published baselines actually reproduced; protocol and metrics shared; instructor-approved deviation if needed.
- [ ] No test leakage from model selection or XAI tuning.
- [ ] GATv2 + multiscale CNN trained; actual evaluation and ablations reported.
- [ ] XAI faithful and validated against known experimental ligand-target evidence; coverage and limitations stated.
- [ ] Source code, requirements.txt, config, tests, dataset scripts and README present.
- [ ] Clean checkout setup and rerun instructions tested by the other member; optional notebook runs from clean kernel.
- [ ] Repository has no secrets, prohibited data or unintended large files; instructor access verified.
- [ ] Final slides contain actual results with citations and both member names.
- [ ] Tag a reviewed submission revision (e.g. `v1.0-submission`) and create ZIP from that revision.
- [ ] Verify bundle opens and contains required files; submit to Google Classroom and confirm upload manually.

## Initial status

The specification identifies verified research sources and an intended implementation; it is not a completed experiment or GitHub repository. Update `docs/PROJECT_STATUS.md` with real evidence after each phase.
