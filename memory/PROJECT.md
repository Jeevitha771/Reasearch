# Project guide

FOQFL is a CPU-simulated, fixed-total-measurement quantum federated learning benchmark. The research question is whether adaptive shot allocation improves gradient estimation while protecting variance in an estimated malignant-class direction. The WDBC hospitals are simulated. The project makes no clinical, privacy, quantum speedup or novelty guarantee.

## Model and protocol

The binary model uses four qubits, eight trainable angles, a Pauli expectation f in [-1,1], signed labels and loss (f-y)^2/2. Scores for classification are (1+f)/2. All clients share theta, sample one training example each per round, and contribute with weights n_i/N. The server performs SGD. The proxy direction uses development data. A shared forward residual is reused for scheduling and the gradient. Independent pilot measurements choose integer counts and independent production measurements estimate gradients. A cell is a client/example/angle/sign circuit. The guard is conditional on simultaneous coefficient coverage and the frozen estimated direction.

## Code map

- src/foqfl/data.py, partitions.py, data_artifacts.py prepare splits, simulated clients and receipts.
- quantum.py, sampling.py, gradients.py implement circuits, finite-shot outcomes, ledgers and estimators.
- protection.py, intervals.py, scheduler.py implement direction estimation, coefficient bounds and allocation.
- training.py, federated.py, runs.py and round_artifacts.py implement training and persistent records.
- fixed_states.py, stress.py, gamma.py and their audits cover diagnostics and stress tests.
- evaluation_protocol.py and evaluation.py implement frozen evaluation. Do not rescore or tune the locked holdout.
- ctg.py, ctg_data.py and ctg_circuit.py cover the secondary CTG work, which used a synthetic fallback.
- scripts/phase19_sweep.py verifies or resumes fixed-state budget experiments. scripts/phase19_analysis.py computes paired summaries. scripts/build_phase19.py builds the separately versioned manuscript.
- tests/ contains regression tests. configs/ contains pilot and smoke configurations. uv.lock fixes dependencies.

## Method comparisons

Matched Uniform and Matched Trace pay the Guarded overhead and share its production budget. Practical Uniform uses the shots saved by avoiding proxy and pilot measurements. Practical Trace pays its own pilot costs. Comparisons must account for all measurements, including discarded controls. Exact expectations are offline diagnostics and cannot inform adaptive decisions.
