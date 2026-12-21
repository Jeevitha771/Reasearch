"""A one-factor WDBC development sweep with opt-in stationary circuit noise."""

from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from math import floor
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from .config import Method, RunConfig
from .data import load_wdbc, preprocess, split_wdbc
from .federated import draw_round_batches
from .gradients import coefficients
from .partitions import Partition, partition
from .quantum import simulation_scope
from .randomness import Stream, rng
from .runs import code_version, reserve_folder
from .stress_noise import HIGH_NOISE, LOW_NOISE, READOUT_NOISE, SiteSampler, check_noise, mixed_scopes
from .stress_noise import noisy_expectations, site_noise
from .stress_round import METHODS, budget_at, measure_stress_round
from .training import _commit, validation_metrics, validation_pools


GUARDED, MATCHED, PRACTICAL = METHODS
DEFAULT_ROUNDS = 6


@dataclass(frozen=True)
class Scenario:
    clients: int = 3
    partition: Partition = Partition.DIRICHLET
    alpha: float = .1
    assignment: str = "aligned"
    refresh: int = 1
    pilot_fraction: float = .20
    budget: int = 2000


ANCHOR = Scenario()
SCENARIOS = {
    "anchor": ANCHOR,
    "iid": replace(ANCHOR, partition=Partition.IID),
    "dirichlet-05": replace(ANCHOR, alpha=.5),
    "dirichlet-02": replace(ANCHOR, alpha=.2),
    "oncology": replace(ANCHOR, partition=Partition.ONCOLOGY),
    "five-sites": replace(ANCHOR, clients=5),
    "reversed-noise": replace(ANCHOR, assignment="reversed"),
    "refresh-five": replace(ANCHOR, refresh=5),
    "pilots-10": replace(ANCHOR, pilot_fraction=.1),
    "pilots-30": replace(ANCHOR, pilot_fraction=.3),
    "budget-1000": replace(ANCHOR, budget=1000),
    "budget-5000": replace(ANCHOR, budget=5000),
    "budget-20000": replace(ANCHOR, budget=20000),
}
SMOKE_CASES = ("anchor", "five-sites", "refresh-five", "budget-20000")


def plan_sweep(pilot: RunConfig, names, seeds, rounds):
    if type(rounds) is not int or not 1 <= rounds <= pilot.rounds:
        raise ValueError("stress rounds must be within the pilot round limit")
    if (pilot.qubits, pilot.angles) != (4, 8):
        raise ValueError("stress sweep requires the four-qubit, eight-angle circuit")
    if not seeds or not set(seeds) <= set(pilot.seeds) or len(seeds) != len(set(seeds)):
        raise ValueError("select distinct seeds from the pilot configuration")
    if not names or len(names) != len(set(names)) or not set(names) <= SCENARIOS.keys():
        raise ValueError("select distinct registered stress cases")
    planned = {}
    for name in names:
        case = SCENARIOS[name]
        if case.refresh > 1 and rounds <= case.refresh:
            raise ValueError("refresh-five needs at least six rounds to exercise the second refresh")
        cells = case.clients * pilot.batch_size * pilot.angles * 2
        pilots = floor(case.pilot_fraction * case.budget / cells)
        if pilots < 2:
            raise ValueError(f"{name} cannot supply at least two pilot shots per sign")
        config = replace(pilot, rounds=rounds, seeds=tuple(seeds), clients=case.clients,
                         label_skew_alpha=case.alpha, shots_per_round=case.budget, pilot_shots_per_sign=pilots)
        schedules = {}
        for method in METHODS:
            schedule = []
            for index in range(rounds):
                plan = budget_at(config, method, index, case.refresh)
                if plan.forward + plan.pilots + plan.direction + plan.production != case.budget:
                    raise RuntimeError("invalid planned stress budget")
                schedule.append(asdict(plan))
            schedules[method] = schedule
        planned[name] = {
            "scenario": asdict(case), "config": asdict(config), "budgets": schedules,
            "actual_pilot_fraction": schedules[GUARDED][0]["pilots"] / case.budget,
        }
    return planned


def conditional_break_even(guarded_trace, production, overhead, practical_trace):
    """Projected total shots for a fixed schedule shape at practical-uniform variance."""
    if practical_trace <= 0:
        return None
    return overhead + production * guarded_trace / practical_trace


def _diagnose(row, gradient, residual, noisy, ideal, batch, cache):
    _, labels, client, weights = batch
    per_example, _, _ = coefficients(client, weights)

    def exact_gradient(values):
        f, shifted = values
        return np.sum((per_example * (f - labels))[:, None] * (shifted[..., 0] - shifted[..., 1]) / 2, axis=0)

    g_noisy, g_ideal = exact_gradient(noisy), exact_gradient(ideal)
    scale = ((per_example * residual.values) / 2)[:, None, None]**2
    coeff = scale * (1 - noisy[1]**2)
    counts = np.asarray(row["production_counts"]).reshape(coeff.shape)
    reference = np.asarray(row["matched_uniform_counts"]).reshape(coeff.shape)
    direction = None if cache is None else cache.estimate.unit
    actual = None if direction is None else float(np.sum(
        direction[None, :, None]**2 * coeff * (1 / counts - 1 / reference)
    ))
    if (row["guard_score"] is not None and actual is not None
            and not np.isfinite(actual)):
        raise RuntimeError("nonfinite protected diagnostic")
    row.update(
        error_sq_vs_noisy=float(np.sum((gradient - g_noisy)**2)),
        error_sq_vs_ideal=float(np.sum((gradient - g_ideal)**2)),
        noisy_to_ideal_sq=float(np.sum((g_noisy - g_ideal)**2)),
        exact_conditional_trace=float(np.sum(coeff / counts)),
        directional_change_vs_matched_uniform=actual,
    )


def _run_seed(config, case, source, seed, folder):
    started = perf_counter()
    prepared = preprocess(source, split_wdbc(source, seed))
    proxy_data, evaluation = validation_pools(prepared, config, seed)
    hospitals = partition(prepared.train, case.partition, seed, config.clients, alpha=case.alpha).hospitals
    profiles = site_noise(hospitals, case.assignment)
    sizes = np.asarray([len(site.rows.labels) for site in hospitals])
    client = np.repeat(np.arange(config.clients), config.batch_size)
    initial = rng(seed, Stream.INITIALIZATION, 0).uniform(-.5, .5, config.angles)
    theta = dict.fromkeys(METHODS, initial)
    history, frozen_history = dict.fromkeys(METHODS), dict.fromkeys(METHODS)
    trajectories = {method: [] for method in METHODS}
    fixed = []
    timings = {"decision_seconds": 0., "offline_seconds": 0.}

    with mixed_scopes() as mixed, simulation_scope() as ideal:
        for index in range(config.rounds):
            batches = draw_round_batches(config, hospitals, seed, index)
            x = np.concatenate([b.angles for b in batches])
            y = np.concatenate([b.labels for b in batches])
            batch = x, y, client, sizes / sizes.sum()
            common_theta = theta[PRACTICAL]
            trace_rows, comparison = {}, {}
            sampled_before = sum(scope.stats.measurement_shots for scope in mixed.values())
            exact_before = sum(scope.stats.diagnostic_settings for scope in mixed.values())
            decision_started = perf_counter()
            for method in METHODS:
                at = theta[method]
                updated, cache, row, residual, gradient = measure_stress_round(
                    SiteSampler(mixed, profiles), config, method, proxy_data, batch, at,
                    seed, index, case.refresh, history[method],
                )
                theta[method], history[method] = updated, cache
                trace_rows[method] = at, row, residual, gradient, cache
                if index == 0 or method == PRACTICAL:
                    comparison[method] = trace_rows[method]
                    frozen_history[method] = cache
                else:
                    _, cache, frozen_row, res, grad = measure_stress_round(
                        SiteSampler(mixed, profiles), config, method, proxy_data, batch, common_theta,
                        seed, index, case.refresh, frozen_history[method],
                    )
                    frozen_history[method] = cache
                    comparison[method] = common_theta, frozen_row, res, grad, cache
            timings["decision_seconds"] += perf_counter() - decision_started
            charges = 3 if not index else 5
            if (sum(scope.stats.measurement_shots for scope in mixed.values()) - sampled_before
                    != charges * config.shots_per_round
                    or sum(scope.stats.diagnostic_settings for scope in mixed.values()) != exact_before):
                raise RuntimeError("stress measurement accounting or diagnostic isolation failed")
            if any(not np.array_equal(block[2].forward.plus_counts,
                                      comparison[PRACTICAL][2].forward.plus_counts)
                   for block in comparison.values()):
                raise RuntimeError("frozen comparison did not share forward outcomes")
            if (comparison[GUARDED][1]["actual_stage_shots"] != comparison[MATCHED][1]["actual_stage_shots"]
                    or comparison[GUARDED][4].measured_at != comparison[MATCHED][4].measured_at):
                raise RuntimeError("matched frozen comparison has inconsistent direction overhead")

            diagnostic_started = perf_counter()
            diagnostic_cache = {}
            for blocks in (trace_rows, comparison):
                for at, row, residual, gradient, cache in blocks.values():
                    key = at.tobytes()
                    if key not in diagnostic_cache:
                        noisy = noisy_expectations(mixed, x, at, np.asarray(profiles)[client])
                        clean = ideal.exact.f(x, at), ideal.exact.shifted(x, at)
                        diagnostic_cache[key] = noisy, clean
                    _diagnose(row, gradient, residual, *diagnostic_cache[key], batch, cache)
            timings["offline_seconds"] += perf_counter() - diagnostic_started

            for method, block in trace_rows.items():
                trajectories[method].append(block[1])
            guarded, practical = comparison[GUARDED][1], comparison[PRACTICAL][1]
            frozen = {method: block[1] for method, block in comparison.items()}
            estimate = conditional_break_even(
                guarded["exact_conditional_trace"], guarded["budget"],
                guarded["total_shots"] - guarded["budget"], practical["exact_conditional_trace"],
            )
            fixed.append({"index": index, "methods": frozen, "additional_measured_shots": 0 if not index else
                          2 * config.shots_per_round, "guarded_break_even_total": estimate})

        diagnostic_started = perf_counter()
        endpoints = {}
        for method in METHODS:
            score = (1 + mixed[LOW_NOISE].exact.f(evaluation.angles, theta[method], noise=READOUT_NOISE)) / 2
            endpoints[method] = validation_metrics(evaluation.labels, score)
        timings["offline_seconds"] += perf_counter() - diagnostic_started
        shots = sum(scope.stats.measurement_shots for scope in mixed.values())
        diagnostics = {"noisy_exact_settings": sum(scope.stats.diagnostic_settings for scope in mixed.values()),
                       "ideal_exact_settings": ideal.stats.diagnostic_settings, **timings}

    report = {"seed": seed, "site_sizes": sizes.tolist(),
              "training_malignant_fraction": [float(np.mean(site.rows.labels == 1)) for site in hospitals],
              "site_depolarizing_probabilities": profiles, "validation_endpoints": endpoints,
              "trajectories": trajectories, "frozen": fixed, "diagnostics": diagnostics,
              "actual_shots": shots, "wall_seconds": perf_counter() - started}
    _commit(folder / f"seed-{seed}.json", report)
    return report


def _summarize(reports):
    paired = [
        (row["methods"][GUARDED], row["methods"][MATCHED], row["methods"][PRACTICAL], row)
        for report in reports for row in report["frozen"]
    ]
    break_even = [row["guarded_break_even_total"] for *_, row in paired
                  if row["guarded_break_even_total"] is not None]
    return {
        "measured_shots": sum(r["actual_shots"] for r in reports),
        "wall_seconds": sum(r["wall_seconds"] for r in reports),
        "diagnostics": {k: sum(r["diagnostics"][k] for r in reports) for k in reports[0]["diagnostics"]},
        "seeds": [r["seed"] for r in reports], "frozen_rounds": len(paired),
        "guarded_statuses": {status: sum(g["status"] == status for g, *_ in paired)
                             for status in sorted({g["status"] for g, *_ in paired})},
        "guarded_mse_vs_noisy": mean(g["error_sq_vs_noisy"] for g, *_ in paired),
        "guarded_mse_vs_ideal": mean(g["error_sq_vs_ideal"] for g, *_ in paired),
        "noisy_to_ideal_mse": mean(g["noisy_to_ideal_sq"] for g, *_ in paired),
        "guarded_minus_matched_noisy_mse": mean(g["error_sq_vs_noisy"] - m["error_sq_vs_noisy"]
                                               for g, m, *_ in paired),
        "guarded_minus_practical_noisy_mse": mean(g["error_sq_vs_noisy"] - p["error_sq_vs_noisy"]
                                                 for g, _, p, _ in paired),
        "guarded_minus_practical_conditional_trace": mean(g["exact_conditional_trace"]
                                                          - p["exact_conditional_trace"] for g, _, p, _ in paired),
        "guarded_lower_conditional_trace_vs_practical": sum(g["exact_conditional_trace"] < p["exact_conditional_trace"]
                                                            for g, _, p, _ in paired),
        "guarded_directional_violations_vs_matched": sum(
            g["directional_change_vs_matched_uniform"] is not None and g["directional_change_vs_matched_uniform"] > 1e-12
            for g, *_ in paired
        ),
        "guarded_mean_validation_ap": mean(r["validation_endpoints"][GUARDED]["average_precision"] for r in reports),
        "practical_mean_validation_ap": mean(r["validation_endpoints"][PRACTICAL]["average_precision"] for r in reports),
        "break_even_usable_rounds": len(break_even),
        "break_even_median_total": median(break_even) if break_even else None,
        "break_even_min_total": min(break_even, default=None),
        "break_even_max_total": max(break_even, default=None),
    }


def save_stress(pilot, root: Path, names, seeds, rounds, suite):
    plan = plan_sweep(pilot, names, seeds, rounds)
    identity = {
        "experiment": "wdbc_stress", "suite": suite, "code_version": code_version(), "plan": plan,
        "noise": {"backend": "default.mixed", "depolarizing": [LOW_NOISE, HIGH_NOISE],
                  "placement": "after each encoding RY, trainable RY and both wires of each CNOT",
                  "symmetric_readout_flip": READOUT_NOISE.flip, "proxy_and_validation_depolarizing": LOW_NOISE},
    }
    output = reserve_folder(root, identity)
    _commit(output / "manifest.json", {
        **identity, "run_id": output.name,
        "versions": {p: version(p) for p in ("numpy", "pennylane", "scipy", "scikit-learn", "cvxpy", "clarabel")},
        "reference_for_frozen_states": Method.PRACTICAL_UNIFORM, "scope": "CPU simulated development",
        "break_even_target": "practical uniform conditional trace at each measured frozen state",
    })
    if suite == "smoke":
        _commit(output / "noise-checks.json", check_noise(seeds[0]))
    source = load_wdbc()
    summaries = {}
    for name in names:
        folder = output / name
        folder.mkdir()
        config = RunConfig(**{**plan[name]["config"], "seeds": tuple(seeds)})
        reports = [_run_seed(config, SCENARIOS[name], source, seed, folder) for seed in seeds]
        summary = _summarize(reports)
        summaries[name] = summary
        _commit(folder / "summary.json", summary)
        print(f"{name}: {summary['measured_shots']} measured shots in {summary['wall_seconds']:.2f}s", flush=True)
    per_seed = sum(s["wall_seconds"] for s in summaries.values()) / (len(names) * len(seeds))
    _commit(output / "summary.json", {
        "status": "passed", "conditions": summaries,
        "total_measured_shots": sum(s["measured_shots"] for s in summaries.values()),
        "standalone_noise_check_shots": 240000 if suite == "smoke" else 0,
        "wall_seconds": sum(s["wall_seconds"] for s in summaries.values()),
        "seconds_per_case_seed": per_seed,
        "projected_full_seconds_at_two_seeds": len(SCENARIOS) * 2 * per_seed,
    })
    return output
