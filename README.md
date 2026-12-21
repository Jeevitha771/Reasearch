# Guarded quantum federated learning

CPU simulation benchmark for a fixed quantum measurement budget across simulated hospitals.

## Quickstart

Read the [simulated pilot report](docs/PILOT.md) for the paired results, two
plots and the decision to revise the design. The final test split stays sealed.
The local release includes aggregate results and code. Earlier phase notes
linked below are available in the original workspace only.

From the project root with uv on PATH, use a new output directory for a clean run.

```sh
uv sync --locked
uv run --locked python -m pytest -q
uv run --locked python -m foqfl train-pilot --config configs/smoke.yaml --results-dir results/09-smoke
```

With the environment already active, omit the uv prefix and sync step.
Expect five one-round runs at seed 11 and 4,000 measured shots altogether.
Repeating the command resumes the same run. See the [replay instructions](docs/PILOT.md#replay)
for the full experiments and local archive verification.

## Prepare the simulated hospitals

After activation, run `python -m foqfl data --config configs/pilot.yaml` for all
three seeds. Use `--seed 11` for one configured seed. The command writes a new
folder per seed under `results/data/` and refuses to overwrite an existing one.
For a deliberate replay, supply a separate root with `--results-dir`.

Each seed shares one train, validation and sealed test split across IID,
classwise Dirichlet and oncology assignments. The simulation fits scaling,
four PCA components and angle ranges centrally on training rows only. Hospital
sizes default to at least 10 with up to 1,000 Dirichlet draws. Set
`--min-site-size` and `--max-attempts` to change these limits.
See [phase 01](docs/phases/01.md) for recorded paths, counts and proxy sampling.

## Check the quantum circuit

Run `python -m foqfl circuit-check` in the isolated environment. It checks gradients
on synthetic inputs and saves an environment manifest, numerical evidence and a
tiny CPU benchmark under `results/circuit/`. Replays need a new `--results-dir`.
The circuit uses RY encoding and two independent RY layers with directed ring
CNOTs and Z(3) readout. All eight parameters passed the sensitivity checks.
See [phase 02](docs/phases/02.md) for the ansatz, API signatures and measured evidence.

Within `foqfl.quantum.simulation_scope()`, `scope.exact` provides offline
diagnostics and `scope.sampled` returns only finite measurement counts.
Pass `scope.sampled` to future schedulers. Probability reuse ends with the scope.
Each measurement call draws fresh outcomes using the supplied RNG.

## Verify finite-shot gradient statistics

Run `python -m foqfl sampling-check` for 20,000 vectorized repetitions at fixed
synthetic circuit settings. It precomputes circuit probabilities for this offline
diagnostic, checks full and conditional gradient covariance and cross-checks
moments with three native finite-shot PennyLane calls. Results go to
`results/sampling/`. Use a fresh `--results-dir` for a replay.

`SampledCircuit.measure` now appends actual counts to its `ledger`. Supply
`contexts` to identify the stage, method, round, client or proxy, example, angle
and sign. Discard events append to the ledger and retain the original shot cost.
`gradients.sample_forward` returns a frozen `SharedResidual`, which supplies the
same values to future scheduling code and gradient estimation. Pilot and
production shifts use separate streams. `estimate_gradient` computes example
products before local averaging and weights local gradients once at the server.
See [phase 03](docs/phases/03.md) for formulas, interfaces and measured evidence.

## Check directions and intervals

Run `python -m foqfl protection-check --config configs/pilot.yaml` to check
validation-only malignant gradient directions and pilot intervals for the three
configured seeds. It also enumerates small binomial cases exactly and saves a
simulated interval-width comparison under `results/protection/`.
Replays need a new `--results-dir`.

`protection.sample_protected_direction` measures the complete validation batch,
then normalizes its mean loss gradient. Norms at or below `1e-10` give an
undefined direction and a reference-allocation fallback.
`summarize_pilots` receives frozen residuals, pilot counts, weights and that
direction. Its count summaries contain trace point coefficients and protected
point/bound coefficients in client, example, angle, plus/minus order.
Clopper–Pearson is the default, with round failure probability 0.05 divided
across every sign-specific cell. Empirical-Bernstein is an ablation.
See [phase 04](docs/phases/04.md) for checks, widths, APIs and the information
exposed by per-example summaries.

## Check shot allocation

Run `python -m foqfl scheduler-check` for constructed fixtures, exhaustive integer
comparisons and a 48-cell timing benchmark. Results go to `results/scheduler/`.
Use a new `--results-dir` for a replay.

`scheduler.allocate_summary` takes only a pilot count summary and production
budget. Its default mode minimizes the trace point objective under the full-box
directional guard. The `uniform` and `sqrt` modes provide the reference and
unguarded comparator. Counts are integers per sign with a fixed total, a default
minimum of two and optional caps. Every guarded result is checked independently
after rounding. Unsafe candidates return the reference with a recorded reason.
The guard compares against a reference with the same production budget.
See [phase 05](docs/phases/05.md) for APIs, tolerances, statuses and limitations.

## Environment

Use uv with the committed `pyproject.toml`, `.python-version` and `uv.lock`.
The lock includes the development group for pytest. A fresh checkout needs uv on
PATH and can use `uv sync --locked` to install the pinned interpreter and dependencies.
Keep the local `.tools/python` directory in this workspace because `.venv` uses it.

### Windows PowerShell

Tested in this workspace with PowerShell 7.7.0, uv 0.14.0 and CPython 3.12.16.
Run from the project root. The local uv executable and cache are ignored.

```powershell
$env:UV_PYTHON_INSTALL_DIR="$PWD\.tools\python"
$env:UV_CACHE_DIR="$PWD\.tools\cache"
$env:MPLCONFIGDIR="$PWD\.tools\mpl"
.\.tools\uv.exe sync --locked --offline
. .\.venv\Scripts\Activate.ps1
.\.tools\uv.exe pip check
python scripts/check_setup.py
```

The offline command uses the populated cache here. For a clean Windows checkout
use `uv sync --locked` and `uv pip check` with uv on PATH instead of the two local
uv commands. That fresh-checkout variant was not tested.

### POSIX shell

Portable example with uv on PATH. Untested on this Windows machine.

```sh
uv sync --locked
. .venv/bin/activate
uv pip check
python scripts/check_setup.py
```

## Individual checks

The setup script runs these checks with the active Python interpreter. Each was
also tested individually in PowerShell.

```sh
python -m foqfl --help
python -m foqfl doctor
python -m foqfl validate-config --config configs/pilot.yaml
python -m foqfl validate-config --config configs/smoke.yaml
python -m pytest -q
```

The doctor imports the research and test packages and solves a small second-order
cone problem with CLARABEL. The validator prints JSON with planned costs per round.
It rejects unknown, repeated or missing fields and checks affordability across all
five methods. The pilot audit checks recorded costs against this plan, including
discarded measurements.

## Pilot conventions

The WDBC pilot uses three simulated hospitals, one uniformly sampled training example
per hospital per round, four qubits, eight active angles, 30 synchronous rounds and
seeds 11, 22 and 33. Label skew alpha and the initial learning rate are both 0.1.
All hospitals share the parameters. The server weights gradients by training-set
size and takes one SGD step per round. Malignant is +1 and benign is −1.
For Pauli expectation `f`, the loss is `(f - y)^2 / 2`. Only metrics use
`(1 + f) / 2`. Keep the final test split sealed.

| Method | Training forward | Proxy direction | Shift pilots | Production |
| --- | ---: | ---: | ---: | ---: |
| guarded_box | 96 | 128 | 384 | 1392 |
| uniform_reference | 96 | 128 | 384 | 1392 |
| trace_reference | 96 | 128 | 384 | 1392 |
| practical_trace | 96 | 0 | 384 | 1520 |
| practical_uniform | 96 | 0 | 0 | 1904 |

Each row totals 2,000 shots. The two reference methods are matched-overhead
diagnostics. Practical methods return saved overhead to production. The proxy
uses two held-out malignant examples each round with a direction threshold of
`1e-10`. Each shifted sign is a separate cell with a minimum of two production
shots. `Budget.reference(round_index)` rotates integer remainders from round zero
in client, example, angle, sign order. The smoke config uses one round, seed 11
and 800 shots, giving four guarded production shots per cell.

## Reproducibility

`foqfl.randomness.rng(seed, Stream, *indices)` rebuilds a NumPy PCG64 stream from
an unsigned 32-bit root seed, a fixed stream number and ordered unsigned indices.
Separate streams cover splits, batches, initialization, validation, training
forward shots, shift pilots and production. Use the same split, batch and
initialization addresses across paired methods. For a shifted cell, use zero-based
round, client, example, angle and sign indices (0 for plus and 1 for minus).
Draw once per address or add a draw index. Recreating an address replays it.

Reserve a folder once with a method and a seed listed in the config.

```sh
python -m foqfl reserve --config configs/smoke.yaml --method guarded_box --seed 11
```

This example was run in PowerShell. Repeating it with unchanged inputs in this
workspace should fail. The CLI exclusively creates `results/<run_id>/manifest.json`
and never replaces an existing directory. Use `--results-dir` to choose a separate
root for a deliberate replay. The 24-digit hexadecimal ID is derived from SHA-256
of canonical JSON containing the method, complete parsed config, seed and code
version. The version combines the installed package version and a digest of
package Python source. The manifest records the Python version and planned
costs. A reservation does not execute any measurements.
