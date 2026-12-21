# Guarded allocation under a 2,000-shot budget

**Decision — revise the design.** In this WDBC CPU simulation, practical uniform achieved the lowest mean gradient error on each of three seeds. Its mean squared error (MSE) was **0.04821**, 5.65% below guarded allocation's **0.05110**. Guarding reduced MSE by 18.57% against uniform when both paid identical overhead. That comparison measures allocation quality. The practical comparison also charges for learning where to allocate.

[Experiment manifest](../results/pilot-report/107fcea5b4c4f8dd/manifest.json) · [Recomputed summary](../results/pilot-report/107fcea5b4c4f8dd/summary.json)

## What one round costs

Each simulated hospital supplies one uniformly drawn training example. The three hospitals share four qubits, eight active angles and the same parameters. Dirichlet label skew is 0.1. Counts below are verified shots per method per round. The validation direction costs 32 forward and 96 shifted shots. Matched controls pay for unused stages. Practical controls reuse savings for production.

| Method | Training forward | Direction | Pilots | Production | Total | Shared-state MSE |
|---|---:|---:|---:|---:|---:|---:|
| Guarded | 96 | 128 | 384 | 1,392 | 2,000 | 0.051095 |
| Matched uniform | 96 | 128 | 384 | 1,392 | 2,000 | 0.062749 |
| Matched trace | 96 | 128 | 384 | 1,392 | 2,000 | 0.071301 |
| Practical trace | 96 | 0 | 384 | 1,520 | 2,000 | 0.068056 |
| Practical uniform | 96 | 0 | 0 | 1,904 | 2,000 | 0.048207 |

**Worked training round, seed 11, update 1.** Each hospital used 32 forward shots to form one residual for the loss `(f − y)² / 2`. Two validation examples with malignant labels supplied the estimated direction. Eight pilots on each of 3 × 8 × 2 shifted circuits informed the schedule. The 48 production counts ranged from 9 to 47, including 9 plus and 10 minus for the first angle at the first hospital. Matched uniform would use 29 each. The estimated trace fell from 0.04615 to 0.03336 and the worst directional variance change inside the confidence box was −0.0000804. These are scheduling estimates.

Fresh production shots supplied the signed differences. Each gradient component used the same residual times half the difference in shifted expectations. The server weighted by training size and took one SGD step at 0.1. Offline development average precision (AP) moved from 0.46882 to 0.48143.

## Shared-state gradient error

For each seed we used checkpoints 0, 2 and 4 of a matched-uniform trajectory. At each checkpoint, methods shared parameters and the sampled batch across 30 full measurement repeats. MSE averages squared Euclidean gradient error against the exact offline minibatch gradient, weighting states equally. Differences below subtract each comparator from guarded.

| Seed | Guarded | Matched uniform | Practical uniform | Δ matched | Δ practical | Paired MC standard error for Δ practical |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 0.059542 | 0.074028 | 0.057037 | −0.014486 | +0.002505 | 0.002127 |
| 22 | 0.061718 | 0.081403 | 0.061061 | −0.019685 | +0.000656 | 0.001027 |
| 33 | 0.032026 | 0.032818 | 0.026522 | −0.000792 | +0.005504 | 0.000666 |

![Guarded minus each uniform comparator at three paired seeds](../results/pilot-report/107fcea5b4c4f8dd/paired-mse.png)

The mean practical gap was +0.002889. Seed 22's difference was smaller than one Monte Carlo standard error. Those recorded errors quantify repeat noise at fixed states only. We reconstructed MSE from squared bias plus 29 times the sum of squared component standard errors. Individual squared errors were unavailable for re-estimating paired uncertainty.

## When total and protected variance disagree

Trace sums production variance across all components. Protected variance projects that same conditional covariance onto the estimated unit direction from malignant validation examples. Both diagnostics use offline exact expectations after scheduling, holding the sampled residual and direction fixed. We counted changes beyond 1e−12 and excluded two undefined directions.

![Counts of improvements in trace and increases in protected variance relative to matched uniform](../results/pilot-report/107fcea5b4c4f8dd/variance-conflict.png)

Matched trace increased protected variance in 141/268 repeats, including 13 where total variance fell. Guarded lowered trace in 250/268 and never increased protected variance against matched uniform. Against **practical uniform**, guarded increased it in 166/268 and practical trace in 186/268. The guard covers a matched production budget and an estimated direction conditional on interval coverage. It does not ensure lower full gradient error, agreement with the exact validation direction or improved recall.

| Guarded decisions | Changed from uniform | Overlap forced uniform | Undefined direction | Numerical fallback | Rounding fallback |
|---|---:|---:|---:|---:|---:|
| Full repeats (270) | 267 | 1 (0.37%) | 2 | 0 | 0 |
| Training (90) | 89 | 0 | 1 | 0 | 0 |

Positive common interval overlap forced equal counts once. Undefined directions retained all charges, including 384 discarded pilot shots each. The 512-shot overhead left 26.9% fewer production shots than practical uniform. Overlap was rare, so the cost of adaptation merits the first follow-up.

**Prespecified ablation, unrun.** Reduce only pilots per sign from eight to four, returning 192 shots to guarded production (1,584). Keep the same states, seeds, streams, repeats, confidence level, direction spending and total budget. Compare mean guarded minus practical-uniform MSE with the current +0.002889. Require a smaller gap and zero covered guard violations against the new matched reference. Report forced-uniform frequency to expose any cost of wider intervals.

## Development training and evidence limits

Training used 30 updates, paired initializations and batches. Development scoring used 60 stratified validation examples per seed (23 malignant), disjoint from the 25-example direction pool (9 malignant). The shared-state experiment used the original validation pool for directions. AP uses continuous `(1 + f) / 2` scores. Scores ≥0.5 count as malignant.

| After 30 updates | Mean AP | Mean malignant recall | Mean macro-F1 |
|---|---:|---:|---:|
| Guarded | 0.91539 | 0.81159 | 0.86323 |
| Practical uniform | 0.91776 | 0.82609 | 0.86944 |
| Practical trace | 0.91220 | 0.84058 | 0.86468 |

Guarded and practical uniform tied on all three metrics for seeds 11 and 33. Seed 22 differences were −0.00711, −0.04348 and −0.01862 respectively. The trajectories diverge, so variance comparisons use only the shared states above. Three seeds and one simulated dataset leave generalization unresolved. The final test split remains sealed. Hardware and external validation evidence are absent.

- Training covered 450 updates and 900,000 measured shots, including 57,984 discarded shots. Training took 19.38 s summed across rounds. Offline scoring took 5.95 s for 27,900 exact settings across 465 batches including initialization.
- Shared states used 24,000 trajectory shots and 2,790,000 shots across 1,395 decisions including 45 fixed schedules. All 45 fixed checks passed with 2,000 production resamples each (136,800,000 additional shots). Offline diagnostics used 5,355 exact settings in 0.18 s. The whole audit took 48.40 s.
- Protected intervals covered 831/831 defined method families with zero covered guard violations. Families share measurements across methods. They are dependent observations.

## Replay

Use the [quickstart](../README.md#quickstart) environment at the project root. PowerShell below uses fresh roots and discovers the generated IDs. Use a new root for each replay. The historical shared-state run used an earlier source revision, so IDs and timings can differ.

```powershell
python scripts/falsify_fixed_states.py --config configs/pilot.yaml --results-dir results/replay/fixed
$fixed = (Get-ChildItem results/replay/fixed -Directory).FullName
python -m foqfl train-pilot --config configs/pilot.yaml --common-audit $fixed --results-dir results/replay/training
$training = (Get-ChildItem results/replay/training -Filter manifest.json -Recurse).DirectoryName
python scripts/build_pilot_report.py $fixed $training results/replay/report
```

The local ZIP includes reviewed aggregates and plots. Replaying produces the detailed records locally. Package this release with `python scripts/package_pilot.py results/archives/foqfl-phase09.zip`. Use the same command with `--verify` to recheck membership, CRCs and byte equality against the workspace. Creation refuses to replace an existing file.
