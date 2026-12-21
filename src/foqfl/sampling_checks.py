"""Offline Monte Carlo checks at fixed settings. No scheduling or training."""

from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pennylane as qml

from .config import validate_seed
from .gradients import (ExactMoments, SharedResidual, ShiftSamples, conditional_covariance,
                        estimate_gradient, full_covariance)
from .quantum import READOUT, ansatz, simulation_scope
from .randomness import Stream, rng
from .runs import code_version, reserve_folder
from .sampling import ShotContext, ShotEstimate, ShotLedger, Stage, _draw_pauli


# Declared independently of observed errors. Apply to each scalar comparison.
MC_STANDARD_ERRORS = 6.0
NUMERICAL_FLOOR = 1e-12
MIN_REPEATS = 10_000


def _comparison(values, target, standard_error):
    error = np.abs(values - target)
    tolerance = MC_STANDARD_ERRORS * standard_error + NUMERICAL_FLOOR
    return {
        "passed": bool(np.all(error <= tolerance)),
        "max_absolute_error": float(np.max(error)),
        "max_tolerance_ratio": float(np.max(error / tolerance)),
    }


def _statistics(draws: np.ndarray, target: ExactMoments, direction: np.ndarray) -> dict:
    n = len(draws)
    centered = draws - target.mean
    mean = draws.mean(axis=0)
    mean_se = np.sqrt(np.maximum(0, np.diag(target.covariance)) / n)
    products = centered[:, :, None] * centered[:, None, :]
    covariance = products.mean(axis=0)
    covariance_se = products.std(axis=0, ddof=1) / np.sqrt(n)
    trace_values = np.sum(centered**2, axis=1)
    direction_values = (centered @ direction) ** 2
    expected_direction = float(direction @ target.covariance @ direction)
    comparisons = {
        "mean": _comparison(mean, target.mean, mean_se),
        "covariance": _comparison(covariance, target.covariance, covariance_se),
        "trace": _comparison(trace_values.mean(), np.trace(target.covariance),
                             trace_values.std(ddof=1) / np.sqrt(n)),
        "direction": _comparison(direction_values.mean(), expected_direction,
                                 direction_values.std(ddof=1) / np.sqrt(n)),
    }
    return {
        "passed": all(v["passed"] for v in comparisons.values()),
        "comparisons": comparisons,
        "exact_mean": target.mean.tolist(),
        "empirical_mean": mean.tolist(),
        "mean_mc_standard_errors": mean_se.tolist(),
        "exact_covariance": target.covariance.tolist(),
        "empirical_covariance_about_exact_mean": covariance.tolist(),
        "covariance_mc_standard_errors": covariance_se.tolist(),
        "exact_trace": float(np.trace(target.covariance)),
        "empirical_trace": float(trace_values.mean()),
        "exact_directional_variance": expected_direction,
        "empirical_directional_variance": float(direction_values.mean()),
        "max_exact_off_diagonal": float(np.max(np.abs(
            target.covariance - np.diag(np.diag(target.covariance))
        ))),
    }


def _contexts(stage, case, examples, *, shifted=False):
    return tuple(
        ShotContext(stage, case, 0, site, example, angle, sign)
        for site, example in examples
        for angle, sign in ([(j, s) for j in range(8) for s in (1, -1)]
                            if shifted else [(None, None)])
    )


def _run_case(name, case_id, f, shifted, labels, forward_shots, shift_shots, client, weights,
              seed, repeats, ledger):
    examples, seen = [], {}
    for site in client:
        site = int(site)
        examples.append((site, seen.get(site, 0)))
        seen[site] = seen.get(site, 0) + 1
    forward = _draw_pauli((1 + f) / 2, forward_shots,
                          rng(seed, Stream.TRAIN_FORWARD, 3, case_id), ledger,
                          _contexts(Stage.TRAIN_FORWARD, name, examples), repetitions=repeats)
    residual = SharedResidual(forward, labels)
    # This discarded pilot work tests accounting and separation. Counts stay fixed.
    _draw_pauli((1 + shifted) / 2, 8, rng(seed, Stream.PILOTS, 3, case_id), ledger,
                _contexts(Stage.PILOT, name, examples, shifted=True), repetitions=repeats)
    ledger.discard(ledger.entries[-1].request, "pilot outcomes excluded from production")
    production = _draw_pauli(
        (1 + shifted) / 2, shift_shots, rng(seed, Stream.PRODUCTION, 3, case_id), ledger,
        _contexts(Stage.PRODUCTION, name, examples, shifted=True), repetitions=repeats,
    )
    observed = estimate_gradient(residual, ShiftSamples(production, Stage.PRODUCTION), client, weights)
    target = full_covariance(f, shifted, labels, forward_shots, shift_shots, client, weights)
    direction = np.arange(1, 9, dtype=float)
    direction /= np.linalg.norm(direction)
    full = _statistics(observed.global_gradient, target, direction)

    fixed_forward = _draw_pauli(
        (1 + f) / 2, forward_shots, rng(seed, Stream.TRAIN_FORWARD, 4, case_id), ledger,
        _contexts(Stage.TRAIN_FORWARD, name + "_conditional", examples),
    )
    fixed = SharedResidual(fixed_forward, labels)
    conditional = conditional_covariance(fixed, shifted, shift_shots, client, weights)
    repeated = SharedResidual(ShotEstimate(
        np.broadcast_to(fixed_forward.plus_counts, (repeats, len(f))),
        np.broadcast_to(fixed_forward.shots, (repeats, len(f))),
    ), labels)
    production = _draw_pauli(
        (1 + shifted) / 2, shift_shots, rng(seed, Stream.PRODUCTION, 4, case_id), ledger,
        _contexts(Stage.PRODUCTION, name + "_conditional", examples, shifted=True), repetitions=repeats,
    )
    observed = estimate_gradient(repeated, ShiftSamples(production, Stage.PRODUCTION), client, weights)
    return {
        "name": name, "examples": len(f), "client": list(map(int, client)), "weights": list(weights),
        "full": full, "conditional": _statistics(observed.global_gradient, conditional, direction),
    }


def _native_crosscheck(x, theta, f, seed, ledger):
    checks = []
    repeats, shots = 2048, 31
    for i in range(3):
        device = qml.device("default.qubit", wires=4,
                            seed=int(rng(seed, Stream.PRODUCTION, 999, i).integers(2**31)))

        @qml.qnode(device, interface=None, diff_method=None, shots=shots)
        def native(features, parameters):
            ansatz(features, parameters)
            return qml.sample(qml.PauliZ(READOUT))

        # Each broadcast entry is an independent finite-shot circuit.
        outcomes = np.asarray(native(np.tile(x[i], (repeats, 1)), theta[i]))
        positive = np.sum(outcomes == 1, axis=-1)[:, None]
        native_result = ShotEstimate(positive, shots)
        context = (ShotContext(Stage.DIAGNOSTIC, "native_pennylane", example=i),)
        ledger.record(native_result, context, repetitions=repeats)
        binomial = _draw_pauli(
            np.array([(1 + f[i]) / 2]), shots,
            rng(seed, Stream.PRODUCTION, 998, i), ledger,
            (ShotContext(Stage.DIAGNOSTIC, "native_binomial", example=i),), repetitions=repeats,
        )
        target = ExactMoments(np.array([f[i]]), np.array([[(1 - f[i]**2) / shots]]))
        checks.append({"native": _statistics(np.asarray(native_result.mean), target, np.ones(1)),
                       "binomial": _statistics(np.asarray(binomial.mean), target, np.ones(1))})
    return {"repeats": repeats, "shots_per_circuit": shots, "settings": checks}


def save_sampling_report(root: Path, seed: int = 11, repeats: int = 20_000) -> Path:
    validate_seed(seed)
    if type(repeats) is not int or repeats < MIN_REPEATS:
        raise ValueError(f"repeats must be at least {MIN_REPEATS}")
    started = perf_counter()
    ledger = ShotLedger()
    random = rng(seed, Stream.INITIALIZATION, 3)
    x, theta = random.uniform(-2, 2, (3, 4)), random.uniform(-2, 2, (3, 8))
    with simulation_scope() as scope:
        f = np.asarray(scope.exact.f(x, theta))
        shifted = scope.exact.shifted(x, theta)
        exact_stats = asdict(scope.stats)
    forward_shots = np.array([11, 17])
    shift_shots = 7 + np.arange(32).reshape(2, 8, 2) % 25
    cases = [
        _run_case("two_clients_batch_one", 0, f[:2], shifted[:2], [1, -1],
                  forward_shots, shift_shots, [0, 1], [0.3, 0.7], seed, repeats, ledger),
        _run_case("two_clients_batch_two", 1, np.repeat(f[:2], 2), np.repeat(shifted[:2], 2, axis=0),
                  [1, 1, -1, -1], np.repeat(forward_shots, 2), np.repeat(shift_shots, 2, axis=0),
                  [0, 0, 1, 1], [0.3, 0.7], seed, repeats, ledger),
        _run_case("zero_residual_floor", 2, np.ones(2), np.zeros((2, 8, 2)), [1, 1],
                  forward_shots, shift_shots, [0, 1], [0.3, 0.7], seed, repeats, ledger),
    ]
    native = _native_crosscheck(x, theta, f, seed, ledger)
    # Verify actual ledger totals independently from outcomes and settings.
    one_stage_cost = sum(int(v) for v in forward_shots)
    shift_cost = int(shift_shots.sum())
    pilot_cost = shift_shots.size * 8
    expected = (
        4 * ((one_stage_cost + pilot_cost + 2 * shift_cost) * repeats + one_stage_cost)
        + 6 * native["repeats"] * native["shots_per_circuit"]
    )
    b1 = np.array(cases[0]["full"]["exact_covariance"])
    b2 = np.array(cases[1]["full"]["exact_covariance"])
    scaling_error = float(np.max(np.abs(b2 - b1 / 2)))
    passed = (
        all(c["full"]["passed"] and c["conditional"]["passed"] for c in cases)
        and all(setting["native"]["passed"] and setting["binomial"]["passed"]
                for setting in native["settings"])
        and cases[0]["full"]["max_exact_off_diagonal"] > 1e-8
        and scaling_error < NUMERICAL_FLOOR and ledger.total_shots == expected
    )
    report = {
        "status": "passed" if passed else "failed", "repeats": repeats,
        "tolerances": {"mc_standard_errors": MC_STANDARD_ERRORS, "numerical_floor": NUMERICAL_FLOOR},
        "covariance_estimator": "second moment about exact mean, independent repeat Monte Carlo SE",
        "cases": cases, "native_crosscheck": native, "batch_two_covariance_scaling_error": scaling_error,
        "ledger": ledger.summary(), "independent_expected_shots": expected,
        "offline_probability_precomputation": exact_stats, "elapsed_seconds": perf_counter() - started,
    }
    identity = {"method": "sampling_check", "seed": seed, "repeats": repeats, "code_version": code_version()}
    folder = reserve_folder(root, identity)
    manifest = {**identity, "run_id": folder.name, "python": sys.version, "interpreter": sys.executable,
                "platform": platform.platform(), "numpy": np.__version__, "pennylane": qml.__version__}
    for name, value in (("manifest.json", manifest), ("summary.json", report)):
        with (folder / name).open("x", encoding="utf-8") as file:
            json.dump(value, file, sort_keys=True, indent=2, allow_nan=False)
            file.write("\n")
    ledger.save(folder / "shots.jsonl")
    print(f"Sampling checks {report['status']}, {repeats} repeats, actual shots {ledger.total_shots}, "
          f"elapsed {report['elapsed_seconds']:.3f}s -> {folder}")
    if not passed:
        raise ValueError(f"sampling checks failed; evidence saved at {folder}")
    return folder

