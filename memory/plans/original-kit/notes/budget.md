# Round accounting

Pilot defaults below are design choices to give a feasible, testable first experiment. Each shot is one execution sampled from one specified circuit. Where possible use count draws and an append-only ledger of calls. The sampler records its actual n, stage, method, round, client or proxy, cell and sign, including discarded measurements. Track analytic evaluations separately. Assert totals from measured calls, independently of requested budgets.

3 sites × 1 local example × 8 parameters × 2 signs = 48 production cells. Training forward = 3 × 32 = 96. For an estimated protected direction sample two malignant validation examples from a held-out proxy pool. Each uses 16 forward shots plus 16 shifts × 3 shots = 64, so cost = 128. Estimate each validation loss gradient, average and normalize. Use a predeclared near-zero norm threshold, e.g. 1e-10, and log undefined directions as such. Fall back to the production reference, without claiming protection for an undefined direction. This simulates a separate accessible proxy set. A federated version must track which data stay local. Charge all requested validation work even on a zero vector.

| Method | Training forward | Direction | Shift pilots | Shift production | Total |
|---|---:|---:|---:|---:|---:|
| Guarded box | 96 | 128 | 384 | 1392 | 2000 |
| Uniform reference with identical overhead, diagnostic | 96 | 128 | 384 | 1392 | 2000 |
| Trace only with identical overhead, diagnostic | 96 | 128 | 384 | 1392 | 2000 |
| Practical trace, no validation | 96 | 0 | 384 | 1520 | 2000 |
| Practical uniform, no pilot or validation | 96 | 0 | 0 | 1904 | 2000 |

Pilot cost = 48 × 8. The reference is 29 production shots per cell. For practical uniform use 40 shots for 32 cells and 39 for 16, rotating the remainder deterministically. Each practical method uses its saved shots for production. Record whether diagnostic overhead was actually executed or is an explicitly labeled hypothetical offline comparison. Only claim a matched empirical run with an actual verified ledger.

Recalculate counts for any changed dimension, batch size or validation refresh. For nondivisible budgets use a deterministic balanced integer reference, compare to that exact vector, and restrict the uniform-only overlap theorem to exactly equal references. Minimum production count is 2 per sign for the first run. Reject unaffordable configurations before training and log the required minimum. Never silently exceed the budget, reuse discarded pilots, or charge a second training forward pass without changing the estimator and accounting.
