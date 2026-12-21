# Baseline methods

## DAQFL-inspired accuracy controls

These controls isolate two accuracy-weighting formulas in the synchronous WDBC pilot. The source PDF was absent from the workspace, so the equation and algorithm locations below come from the phase specification and source fidelity is unverified. [Qu et al., DOI 10.1109/JIOT.2025.3537614](https://doi.org/10.1109/JIOT.2025.3537614)

### Weighting and step size

The phase specification locates accuracy normalization in Eq. 19 on PDF page 6. It identifies a weighted sum in Algorithms 2 and 3 and an extra division by the client count in Eq. 20. Write `a_i` for estimated site accuracy, `w_i = a_i / sum(a)` for its normalized weight, `g_i` for the site's synchronous gradient and `M` for the number of clients.

| Method ID | Server gradient | Effective learning rate on the weighted sum |
|---|---|---:|
| `daqfl_inspired_accuracy_sum` | `Σ w_i g_i` | `η` |
| `daqfl_inspired_accuracy_sum_div_clients` | `(Σ w_i g_i) / M` | `η / M` |
| `practical_uniform` | `Σ (n_i / N) g_i` | Uses `η` with training-size weights |

Each arm starts from shared parameters and takes one server update. The proxies omit the local training in the DAQFL workflow. Local epochs could alter both the accuracy estimates and the gradients, so this comparison concerns the weighting and scaling alone.

### Finite-shot local accuracy

Each site draws four local training rows without replacement from the complement of its current gradient batch. This preserves the pilot's uniform gradient-batch draw and keeps the accuracy rows disjoint from that batch. Four rows fit the minimum hospital size of ten at the pilot's batch size of one. The implementation rejects a site that cannot supply both samples.

Each accuracy row uses 16 finite forward shots at the shared pre-update parameters. A score of 0.5 or higher predicts malignant, including a tie at eight positive outcomes. Accuracy is the fraction of four correct predictions. A site with no correct predictions receives zero weight if another site has a positive score. When all sites score zero, both controls fall back to training-size weights and retain their respective scaling. The subset draws and accuracy shots use dedicated random streams. The round receives only local training rows for accuracy, and it uses finite counts throughout.

| Method | Gradient forward | Accuracy forward | Production | Total |
|---|---:|---:|---:|---:|
| Practical uniform | 96 | 0 | 1,904 | 2,000 |
| Accuracy sum | 96 | 192 | 1,712 | 2,000 |
| Accuracy sum divided by client count | 96 | 192 | 1,712 | 2,000 |

All three methods use balanced integer counts across the 48 production circuits. The controls spend 9.6% of the total on accuracy, leaving fewer shots for the gradient. Any update difference from practical uniform can reflect both the weight choice and that budget tradeoff. A diagnostic aggregates the same control-arm gradients using training-size weights to isolate the effect of reweighting. Its additional shot cost is zero. The estimated weights can change with the data and parameters, so the fixed-objective unbiasedness result does not apply to the accuracy-weighted updates.

### Paired smoke at seed 11

Run from the project root with the isolated environment active.

```powershell
python -m foqfl accuracy-smoke --config configs/pilot.yaml --seed 11 --results-dir results/accuracy-smoke
```

The comparison uses one round at the pilot's 2,000-shot budget and shares the initial parameters, gradient batch and forward outcomes. The controls also share accuracy and production outcomes by replaying the same random addresses. All 6,000 shots are charged across their three separate ledgers. The recorded run is under [results/accuracy-smoke/dda0e84b5a5160186bd49587](../results/accuracy-smoke/dda0e84b5a5160186bd49587/summary.json).

The sampled accuracies and normalized weights were both `[0, 0.5, 0.5]`. The update norms at learning rate 0.1 were 0.05158 for practical uniform, 0.06038 for the accuracy sum and 0.02013 for the divided control. At learning rate 0.3 the divided control matched the summed update at 0.1, with maximum component difference 3.47e−18. Recombining the control's same measured local gradients with training-size weights changed the summed gradient by a norm of 0.10925.

One simulated round verifies the implementation and scaling. It supplies no evidence about convergence, classification performance or the original workflow's performance.

## Phase 11 paired controls

The method registry in [controls.py](../src/foqfl/controls.py) lists the five original pilot arms, two adaptive extensions, logistic regression and the two accuracy proxies above. The two-round command runs the first eight methods. The accuracy proxies have their own one-round command. All phase 11 quantum arms use the same training-size weights and server SGD step.

### Classical FedAvg

Each site receives the current logistic coefficients, takes one local binary cross-entropy SGD step at learning rate 0.1 on the shared pilot batch draw, and returns its updated model. The server averages models with weights `n_i / N` from training sizes. Each such exchange counts as one communication round. Four trainable feature slopes and an intercept start at zero. These five parameters are three fewer than the circuit's eight trainable angles (37.5% fewer). A linear classifier on the same four transformed features needs five coefficients including the intercept. Parameter counts alone cannot match the expressiveness of the models. Quantum shots are N/A for logistic regression, stored as JSON null.

### Temporal allocation

`coordinate_ema` is an independent fixed-budget heuristic. It pays only the training-forward cost and starts with the rotating balanced production reference. History belongs to one trajectory. Start with empty history for each run and pass each completed round's returned history to the next round. Seed and round mismatches raise an error.

After production, record the measured global gradient and estimate a variance coefficient for each coordinate. For each cell with count `s`, shifted sample mean `fhat`, shared training residual `r` and example weight `c = p_i / batch_size`, use

```text
v_j = sum over cells of angle j of (c r / 2)^2 (1 - fhat^2) s / (s - 1)
```

This estimates a sum of per-shot variance contributions, conditional on the residual. Clip gradient observations to [−2, 2] and variance coefficients to [0, 4]. Initialize both moving averages at the first observations. Each later update retains 90% of the old value and adds 10% of the new observation. At the next round use only the completed averages.

```text
priority_j = clip(variance_EMA_j / (gradient_EMA_j^2 + 0.001), 0.25, 16)
```

Reserve the per-sign minimum, then divide the surplus in proportion to priorities. Floor each coordinate's quota and give remaining shots to the largest fractional remainders, breaking ties by coordinate index. Balance counts across examples and signs for each coordinate with rotating extras. Equal priorities, including all-zero variances, use the same rotating reference as practical uniform.

### Local trace allocation and method differences

`within_client_trace` splits the production budget as evenly as integer counts allow, rotating extra shots among sites. Each site then uses its own pilot trace coefficients and the existing bounded square-root solver. A zero-coefficient site uses balanced counts. Every site pays identical forward and pilot costs, so total spending across sites differs by at most one shot.

Minimizing `Σ v_h / s_h` at a fixed total gives `s_h ∝ √v_h` for interior cells, with bounded water filling at the limits. We count that rule once per constraint and cost setting. The local version adds client quotas. The guard adds a directional constraint. The table shows the first-round production allocations actually measured at seed 11.

| Registered method | Forward | Direction | Pilots | Production by site | Development AP after two rounds |
|---|---:|---:|---:|---|---:|
| `guarded_box` | 96 | 128 | 384 | 161 / 714 / 517 | 0.50578 |
| `uniform_reference` | 96 | 128 | 384 | 464 / 464 / 464 | 0.50657 |
| `trace_reference` | 96 | 128 | 384 | 58 / 816 / 518 | 0.49446 |
| `practical_trace` | 96 | 0 | 384 | 62 / 892 / 566 | 0.50238 |
| `practical_uniform` | 96 | 0 | 0 | 640 / 640 / 624 | 0.50411 |
| `coordinate_ema` | 96 | 0 | 0 | 640 / 640 / 624 | 0.49750 |
| `within_client_trace` | 96 | 0 | 384 | 507 / 507 / 506 | 0.50160 |
| `fedavg_logistic` | N/A | N/A | N/A | N/A | 0.94609 |

The temporal control matched practical uniform on the initial draw. It differed on 48/48 sign cells in round two. The within-client and practical trace policies differed on 44/48 cells in round one at the same parameters and budget. All 21 pairs of quantum schedules differed in at least one round. After the first step, methods can reach different parameters.

All eight arms use the same simulated WDBC split, training-only feature transform, hospital assignments, gradient draws and 60-case development evaluation pool. Each quantum arm starts at the same circuit initialization. The seven offline evaluations used 420 exact settings, separately timed at 0.057 s total. Average precision (AP) is exploratory. One seed and two rounds are insufficient to judge convergence or generalization.

```powershell
python -m foqfl controls-smoke --config configs/pilot.yaml --seed 11
```

Use a fresh `--results-dir` for a replay. See the [experiment manifest](../results/controls-smoke/27f356ec662216ad95d01096/manifest.json) and [paired summary](../results/controls-smoke/27f356ec662216ad95d01096/summary.json).
