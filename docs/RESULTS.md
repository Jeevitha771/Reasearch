# WDBC frozen evaluation and common-state audit

Guarded minus practical uniform averaged **-0.10 percentage points** in held-out average precision across 10 pairs. The exploratory paired bootstrap interval was **[-0.34, +0.12]** points. The frozen paired t interval was [-0.38, +0.18] points. Both span zero.

[Frozen protocol](../results/evaluation/0cb581a12fb5e83c8e76890d/protocol.json) · [Locked evaluation](../results/evaluation/0cb581a12fb5e83c8e76890d/primary/summary.json) · [Audit output](../results/analysis/e334ba396a71751f6f41525e/summary.json)

## Locked holdout

| Method | Mean AP | Mean malignant recall | Mean macro-F1 |
|---|---:|---:|---:|
| Guarded | 0.924 | 0.713 | 0.849 |
| Matched uniform | 0.925 | 0.719 | 0.851 |
| Practical uniform | 0.925 | 0.719 | 0.850 |

Differences below subtract each comparator from guarded. Intervals are exploratory, paired and in percentage points.

| Metric | Practical uniform difference [95%] | Matched uniform difference [95%] |
|---|---:|---:|
| Average precision | -0.10 [-0.34, +0.12] | -0.16 [-0.49, +0.18] |
| Malignant recall | -0.62 [-2.19, +0.62] | -0.62 [-1.88, +0.94] |
| Macro-F1 | -0.06 [-0.80, +0.53] | -0.16 [-0.75, +0.44] |

![Individual seed AP differences and paired intervals](../results/analysis/e334ba396a71751f6f41525e/heldout-ap.png)

AP is scikit-learn average precision, the sum of precision weighted by recall increments, from the unthresholded finite-shot scores. Trapezoidal PR area is a different statistic. Recall and macro-F1 apply the frozen score threshold of 0.5. The aggregates permit an independent reconstruction of paired AP differences. Per-case scores were omitted from the frozen artifacts, so the audit checks the AP code path without recomputing AP from case-level predictions.

All 30/30 planned cells completed. The final record contains 0 failed and 0 skipped cells and 0 recorded failed attempts. Unselected methods remain protocol exclusions. A missing or extra paired seed fails the audit. The script uses every locked pair.

The fixed split has 86 test examples. Intervals resample seed-level pairs, so they describe run-to-run variation, including finite test measurement noise, conditional on this cohort. The design estimates neither patient-sampling nor split-to-split uncertainty from the locked panel.

The archived split receipts show that every frozen training batch came from the seed-11 training split. Training, validation and test identities are disjoint within it. The test data were accessed for scoring after the training seal. Other earlier development splits can overlap this holdout.

| Earlier split | Holdout examples in training | Holdout examples in validation |
|---|---:|---:|
| 22 | 52 | 16 |
| 33 | 59 | 12 |

[All seed metrics](../results/analysis/e334ba396a71751f6f41525e/heldout-seeds.csv)

## Common-state development diagnostics

Each of the three development seeds contributes three shared checkpoints and 30 full draws per checkpoint. The full-draw MSE is the mean squared Euclidean error against the exact minibatch gradient for that state. Divide by eight for MSE per angle. The dimensionless column averages the seed-specific ratios of summed MSE to mean squared exact gradient norm across that seed's checkpoints.

| Method | Summed MSE | MSE per angle | Normalized MSE |
|---|---:|---:|---:|
| Guarded | 0.05110 | 0.00639 | 0.209 |
| Matched uniform | 0.06275 | 0.00784 | 0.257 |
| Matched trace | 0.07130 | 0.00891 | 0.290 |
| Practical trace | 0.06806 | 0.00851 | 0.279 |
| Practical uniform | 0.04821 | 0.00603 | 0.197 |

| Seed | Guarded MSE | Matched uniform MSE | Practical uniform MSE | Δ vs matched | Δ vs practical |
|---|---:|---:|---:|---:|---:|
| 11 | 0.05954 | 0.07403 | 0.05704 | -0.01449 | +0.00251 |
| 22 | 0.06172 | 0.08140 | 0.06106 | -0.01968 | +0.00066 |
| 33 | 0.03203 | 0.03282 | 0.02652 | -0.00079 | +0.00550 |

Paired mean summed MSE change against matched uniform was -0.01165, with exploratory bootstrap interval [-0.01856, -0.00376].

Paired mean summed MSE change against practical uniform was +0.00289, with exploratory bootstrap interval [+0.00106, +0.00485].

![Seed-level normalized error and protected variance differences](../results/analysis/e334ba396a71751f6f41525e/common-states.png)

Protected variance is the exact conditional production variance along the frozen estimated validation direction. Changes compare methods at the same parameters, training batch, forward outcomes and estimated direction. The rate counts increases above 1e−12. Undefined directions are outside its denominator.

| Reference | Guarded variance | Reference variance | Mean Δ protected variance | Mean Δ total trace | Increases |
|---|---:|---:|---:|---:|---:|
| Matched uniform | 0.00520 | 0.00699 | -0.00178 | -0.01189 | 0/268 (0.0%) |
| Practical uniform | 0.00520 | 0.00510 | +0.00011 | +0.00335 | 166/268 (61.9%) |

Matched trace increased protected variance in 141/268 defined repeats. Practical trace did so in 186/268 against its practical reference. Matched trace lowered total trace while raising protected variance in 13 repeats. This is a conflict between different objectives for shot allocation.

In 270 common-state guarded draws, the status counts were 267 guarded, 1 forced uniform by positive overlap, 2 undefined direction, 0 numerical fallback and 0 rounding fallback. The fixed-state source records had 0 covered guard violations and 831/831 covered protected families. Methods shared draws. Common-state exact variance evidence comes from the development experiment.

[All development seed values](../results/analysis/e334ba396a71751f6f41525e/common-state-seeds.csv) · [Paired intervals](../results/analysis/e334ba396a71751f6f41525e/paired-intervals.csv)

## Method costs, runtime and scope

| Method | Forward | Validation direction | Pilots | Production | Total per round |
|---|---:|---:|---:|---:|---:|
| Guarded | 96 | 128 | 384 | 1392 | 2,000 |
| Matched uniform | 96 | 128 | 384 | 1392 | 2,000 |
| Practical uniform | 96 | 0 | 0 | 1904 | 2,000 |

Frozen checkpoints reconciled 1,800,000 training shots, including 153,600 discarded shots. The 2,641,920 separately logged scoring shots used 1,024 per example per method and seed. The recorded training-round time sums to 20.85 s. Recorded test readout time was 0.26 s in total. Common-state decision measurements cost 2,790,000 shots, production resampling cost 136,800,000, and trajectories cost 24,000. The common-state run took 48.40 s including 0.18 s for exact diagnostics at 5,355 settings. The frozen run logged 0 exact test settings. These are local simulator timings.

Guarded allocation minimizes a pilot trace estimate under a matched-production directional constraint. The matched trace arm uses the same pilot objective without that constraint. Practical trace skips direction spending. Practical uniform spends avoided direction and pilot overhead on production. All fixed-objective arms apply the same training-size weights and one server SGD step. The saved solver and ledger audit confirms every locked guarded round used a reported optimal CLARABEL solution and a verified integer guard. Solver optimality refers to the continuous allocation.

The gradient estimate uses one shared forward residual per example for all angles, with fresh production shots after pilot allocation. For a fixed schedule the full per-example covariance is `(e² + F)D + Fggᵀ`, where `e` is the exact residual, `F` is forward variance, `g` is the exact derivative and `D` is production derivative covariance. It includes the product term and cross-angle covariance. For adaptive counts, the first term becomes the expectation of `r² D(s)` over residual and scheduling randomness. The conditional guard controls only the production variance at the matched budget, when the true coefficients lie inside the box. The held-out development direction is estimated from two malignant validation examples per draw. Recall and average precision require separate trajectory evidence. The practical-uniform comparison uses its larger production budget.

The bootstrap resamples whole paired seed differences. For three seeds it enumerates all 27 ordered resamples. For ten seeds it uses 50,000 PCG64 draws with seed 160016. Adjacent rounds and shared measurement draws are correlated. The intervals are descriptive for these small samples and this simulator.
