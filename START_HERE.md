# Codex kickoff — XAI-GAT-DTA

**Project:** Explainable Drug-Target Affinity Prediction Using Molecular Graph Attention Networks and Pretrained Protein Language Models  
**Team:** two members  
**Submission:** Google Classroom  
**Working repository name:** `xai-gat-dta`  
**Task type:** supervised affinity regression, not binary DTI classification.

## How to use this pack

1. Create or select a new local project directory. Copy all six Markdown files in this pack into its root. Open that directory in Codex with terminal access. Keep the files together so that `AGENTS.md` can refer to the other specifications.
2. Provide the following prompt to Codex (replace placeholders only if you know the values):

```text
Read AGENTS.md, 01_REPOSITORY_SETUP.md, 02_DATA_AND_BENCHMARKS.md,
03_MODEL_XAI_AND_EXPERIMENTS.md and 04_TEAM_AND_SUBMISSION.md in full.
Implement Phase 0 (repository scaffold, environment, tests, CI and documentation)
and Phase 1 (verified dataset download, preprocessing, split audit and EDA).
Use this working directory; inspect existing files before modifying anything.
Default to a private GitHub repository named xai-gat-dta under my authenticated
GitHub account. Check gh auth status; do not invent credentials or overwrite an
existing remote. If authenticated and there is no conflicting repository, create
and push it; otherwise report the exact blocker. Do not publish raw datasets,
model weights, credentials or third-party code with unverified licenses.
Run real tests and dataset audits, report actual outputs, and commit only verified
work. Do not train the full baseline models yet. Leave a clear next-phase plan,
actual repo URL (if created), exact commands and a list of incomplete tasks.
```

## Before starting

- Git, a supported Python interpreter (3.10 or 3.11 recommended), and GitHub CLI (`gh`) should be installed. Use the environment already available if compatible; record the actual version.
- GitHub account authentication and network access are needed to create the remote and download source data. If unavailable, Codex should complete the local work it can and mark remote/download-dependent tasks blocked.
- Member names and GitHub handles are not yet supplied. Use `Member A` and `Member B` in planning only; never invent names, handles, credentials or affiliations.
- Repository visibility is private by default. Share access only with the named teammate and instructor when required. Verify course requirements before making anything public.

## Definition of success for this kickoff

A real local Git repository with a clean scaffold, reproducible setup and executable data scripts; a verified GitHub remote if authentication permits; DAVIS/KIBA data provenance, integrity and split audit reports if downloads succeed; actual tests and EDA; no fabricated results. Later phases implement both baselines, the proposed model, XAI and the final submission.

The documents are instructions, not evidence that a repository or model has already been created.
