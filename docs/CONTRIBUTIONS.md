# Contributions

## Development review, 20 December 2026

[PR 4](https://github.com/HassanG04/xai-gat-dta/pull/4) contains the
repeated development runner and aggregate evidence. The owner-authorized
local study results were verified using `scripts/report_repeated_cv.py`
and `scripts/report_explanations.py`. The
[performance report](DEVELOPMENT_RESULTS.md) and
[attribution report](EXPLANATION_RESULTS.md) describe the outcomes.
No external grading approval or formal submission is implied.

Git history credits **Hassan Gebril** and **Mahmoud Maher El-Said**. The
review package uses those names without assigning arbitrary contribution
percentages and bundles the aggregate report, presentation, source
archive, and verification instructions for team review.

## Initial setup

The project owner supplied the benchmark specifications, authorized P0/P1,
and confirmed the private research scope. Initial repository scaffolding
and data governance modules established the verified DAVIS and KIBA
Setting 1 foundation.

Member A owns provenance and benchmarking. Member B independently checks
the setup, original fold reconstruction, and molecular validation. Open an
issue with acceptance criteria before each workstream, use a feature branch,
and obtain teammate review before merging. Record the actual pull request,
reviewer, commands, and outcome here.

## Scratch revision

The revised branch incorporates the implementation merged through PR #2
and the private approval recorded at `452f505`. The revision adds the
scratch models, independent audit, test isolation, notebook, and
explanation checks. Member A reviews TCBB ordering, scope, metric
definitions, and structural evidence. Member B reviews graph and sequence
representations, fold separation, and attribution behavior. Review remains
tracked in [issue 1](https://github.com/HassanG04/xai-gat-dta/issues/1).
