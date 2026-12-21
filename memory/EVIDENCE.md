# Evidence and limitations

For the completed Phase 20–21C1 work, see [CURRENT.md](CURRENT.md) and
the corresponding [phase records](phases/). The Phase 19 evidence below is
retained for historical context.

## Phase 19

The fixed-state study used 30 checkpoints from ten Matched Uniform training seeds, three checkpoint positions, ten repeats, five methods and five budgets. It used training and development proxy rows only. No locked holdout scoring occurred. The manifest and compressed state ledgers are under results/phase19-sweep/. Independent verification reconstructed 7,500 rounds and 57,000,000 shots. The 960,000 discarded shots are included in that total. Offline exact diagnostics used 1,530 settings. A failed preflight consumed an additional 1,900,000 shots and 51 settings without a usable state file and is recorded separately.

| Total shots | Guarded MSE | Practical Uniform MSE | Guarded minus Practical Uniform, paired 95% interval |
| ---: | ---: | ---: | --- |
| 1,000 | 0.13329 | 0.08003 | +0.053260 [0.040737, 0.072648] |
| 2,000 | 0.04164 | 0.04222 | -0.000579 [-0.001637, +0.000568] |
| 5,000 | 0.01699 | 0.02029 | -0.003295 [-0.005592, -0.001558] |
| 10,000 | 0.01139 | 0.01332 | -0.001934 [-0.003004, -0.000997] |
| 20,000 | 0.00902 | 0.00978 | -0.000754 [-0.001358, -0.000237] |

Guarded beat Matched Uniform in MSE at all budgets. Its extra proxy and pilot cost is 512 shots versus Practical Uniform. Guarded used about 3.21 to 3.39 times the simulator runtime of Practical Uniform. There were zero covered certificate violations among 1,500 Guarded draws and two numerical fallbacks at 20,000 shots. Protected variance increases versus Practical Uniform were 298, 116, 0, 0 and 2 of 300 in increasing budget order. Intervals resample whole seed blocks and are pointwise descriptive intervals.

The results favor Guarded fixed-state gradient quality at the three higher tested budgets. Practical Uniform wins at 1,000 and the 2,000-shot interval spans zero. The sweep does not establish improved retrained accuracy, hardware throughput or true population-direction protection.

## Earlier locked evaluation

The frozen WDBC panel reported Guarded minus Practical Uniform AP of -0.10 percentage points with exploratory paired interval [-0.34, +0.12]. Ten paired seeds share one 86-example holdout. Earlier development splits overlap that holdout. Per-case scores were not retained, so case-level PR and ROC curves cannot be reconstructed. Preserve results/evaluation/0cb581a12fb5e83c8e76890d/ unchanged.

## Manuscripts and source evidence

The current preview is results/phase19-manuscript/preview.pdf. Earlier previews and the original manuscript remain preserved. Figure data and provenance are in the same directory. The DAQFL abstract supports accuracy-based aggregation and local QNNs, while the exact formula, normalization and training workflow remain unverified without full text. See references/sources.md and phases/17.md. Phase 18 figures and source checks are recorded in phases/18.md.

## Future work

The follow-up kit proposes a source verification, fair comparisons, non-IID and noise sensitivity, and a predeclared expanded training study. Choose optional extensions before protocol freeze. Treat all WDBC work as retrospective given previous exposure. Keep scoring separate from selection and report unfavorable outcomes. See plans/SPEC.md for the full proposed design.
