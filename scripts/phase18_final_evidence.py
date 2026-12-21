"""Ledger, numerical, and covariance checks for the final Phase 18 preview."""

from itertools import product
from math import comb, isclose

import numpy as np

from foqfl.evaluation_protocol import plan_config, planned_cells
from foqfl.gradients import SharedResidual, conditional_covariance, full_covariance
from foqfl.sampling import ShotEstimate

from .build_manuscript import ANALYSIS, check, file_bytes, manuscript_files, read
from .phase18_evidence import METHODS, PANEL, SHARD, allocation_heatmap


def allocation_summary(previous_data):
    """Average actual production counts after checking the locked receipts."""
    plan = read(PANEL / "protocol.json")["plan"]
    seal = read(SHARD / "training-seal.json")
    config = plan_config(plan)
    counts = {method: [] for method in METHODS}
    paths = set()
    for seed, method in planned_cells(plan):
        for r in range(config.rounds):
            path = f"training/seed-{seed}/{method}/round-{r:04d}.json"
            paths.add(path)
            record = read(SHARD / path)
            row = record["round"]
            check((row["method"], row["seed"], row["round_index"]) == (method, seed, r)
                  and row["measurement_accounting"] == "actual" and not row["hypothetical"],
                  f"misidentified or hypothetical allocation {path}")
            counts[method].append(allocation_heatmap(record, config))
    check(paths == set(seal["checkpoint_hashes"]), "allocation records do not match the training seal")

    methods = {}
    for method, matrices in counts.items():
        array = np.asarray(matrices)
        budget = previous_data["budget"][method]["production"]
        check(array.shape == (len(config.seeds)*config.rounds, config.clients, config.angles)
              and np.all(array.sum(axis=(1, 2)) == budget), "aggregate shot counts do not reconcile")
        total = array.sum(axis=0)
        methods[method] = {
            "checkpoints": len(array), "production_shots": int(total.sum()),
            "total_by_hospital_parameter": total.tolist(), "mean_by_hospital_parameter": array.mean(axis=0).tolist(),
            "min_by_hospital_parameter": array.min(axis=0).tolist(),
            "max_by_hospital_parameter": array.max(axis=0).tolist(),
        }
    return {"panel": PANEL.name, "seeds": list(config.seeds), "rounds_per_seed": config.rounds,
            "checkpoints": len(paths), "methods": methods}


def audited_ap(previous):
    """Reconcile the plotted means, intervals, and seed points with the frozen evidence."""
    files = manuscript_files()
    for name in ("evidence.json", "generated/evidence.tex", "generated/tables.tex", "generated/references.bib"):
        check(files[name] == file_bytes(previous / name), f"changed numerical or citation input: {name}")
    evidence = read(previous / "evidence.json")["values"]
    report = read(ANALYSIS / "summary.json")
    endpoint = report["locked"]["metrics_by_seed"]
    methods = report["paired"]["test"]
    result = {}
    for baseline in METHODS[1:]:
        row = methods[baseline]["average_precision"]
        values = {key: by_arm["guarded_box"]["average_precision"] - by_arm[baseline]["average_precision"]
                  for key, by_arm in endpoint.items()}
        check(values == row["seed_differences"] and len(values) == row["pairs"]
              and isclose(np.mean(list(values.values())), row["mean"], abs_tol=1e-15)
              and row["interval"][0] <= row["mean"] <= row["interval"][1], "locked AP endpoints disagree")
        result[baseline] = {"seed_differences_pp": {key: 100*value for key, value in values.items()},
                            "mean_pp": 100*row["mean"], "interval_pp": [100*v for v in row["interval"]]}
    practical = result["practical_uniform"]
    expected = [evidence[key]["raw"] for key in ("APEffect", "APBootLow", "APBootHigh")]
    check([practical["mean_pp"], *practical["interval_pp"]] == expected,
          "primary AP plot and manuscript macro disagree")
    return result


def covariance_audit():
    """Compare Eq. (4) to exact finite-outcome enumeration, with an adaptive schedule."""
    f = np.array([.25])
    y = np.array([1])
    # The first two angles have nonconstant outcomes. The remaining six are deterministic.
    shifted = np.ones((1, 8, 2))
    shifted[0, :2] = [[.5, -.5], [.25, -.75]]
    fa = shifted[0, :2].ravel()
    p_forward_plus = (1 + f[0])/2
    forward_variance = (1 - f[0]**2)
    g = (shifted[0, :, 0] - shifted[0, :, 1])/2

    def enumerate_covariance(adaptive):
        state_mass, states = [], []
        production, raw_d = np.zeros((8, 8)), np.zeros((8, 8))
        for plus, mass in ((0, 1-p_forward_plus), (1, p_forward_plus)):
            s = np.ones((1, 8, 2), dtype=int)
            # The total is held fixed while the allocation depends on the forward result.
            s[0, :2] = [[1, 1], [2, 2]] if adaptive and not plus else [[2, 2], [1, 1]]
            residual = SharedResidual(ShotEstimate([plus], [1]), y)
            production += mass * conditional_covariance(residual, shifted, s, [0], [1]).covariance
            raw_d += mass * np.diag(np.sum((1-shifted[0]**2)/s[0], axis=1)/4)
            ns = s[0, :2].ravel()
            for successes in product(*(range(n+1) for n in ns)):
                prob = mass
                for k, n, expectation in zip(successes, ns, fa, strict=True):
                    p = (1+expectation)/2
                    prob *= comb(n, k) * p**k * (1-p)**(n-k)
                means = (2*np.asarray(successes)/ns-1).reshape(2, 2)
                observed = np.zeros(8)
                observed[:2] = residual.values[0]*(means[:, 0]-means[:, 1])/2
                state_mass.append(prob)
                states.append(observed)
        states, weights = np.asarray(states), np.asarray(state_mass)
        check(isclose(weights.sum(), 1, abs_tol=1e-14), "outcome probabilities do not sum to one")
        mean = weights @ states
        centered = states - mean
        direct = centered.T @ (weights[:, None]*centered)
        shared = forward_variance*np.outer(g, g)
        factored = ((f[0]-y[0])**2 + forward_variance)*raw_d + shared
        return direct, production + shared, factored, s

    exact, combined, factored, _ = enumerate_covariance(adaptive=True)
    fixed, fixed_combined, _, fixed_s = enumerate_covariance(adaptive=False)
    offline = full_covariance(f, shifted, y, [1], fixed_s, [0], [1]).covariance
    errors = {"adaptive_law_of_total_covariance_max_error": float(np.max(np.abs(exact-combined))),
              "fixed_reduction_max_error": float(np.max(np.abs(fixed-fixed_combined))),
              "fixed_offline_implementation_max_error": float(np.max(np.abs(fixed-offline))),
              "invalid_adaptive_factorization_max_error": float(np.max(np.abs(exact-factored))),
              "shared_forward_off_diagonal_example": float(exact[0, 1])}
    check(max(errors[k] for k in ("adaptive_law_of_total_covariance_max_error", "fixed_reduction_max_error",
                                  "fixed_offline_implementation_max_error")) < 1e-14
          and errors["invalid_adaptive_factorization_max_error"] > 1e-3
          and abs(errors["shared_forward_off_diagonal_example"]) > 1e-3,
          "the covariance audit failed or did not exercise the adaptive and off-diagonal terms")
    return errors
