"""Compare measured allocation rules at fixed states, then audit them offline."""

from dataclasses import asdict
from time import perf_counter

import numpy as np

from .config import Method
from .federated import draw_round_batches, measure_round, run_round
from .gradients import SharedResidual, ShiftSamples, coefficients, conditional_covariance, estimate_gradient
from .quantum import simulation_scope
from .randomness import Stream, rng
from .sampling import ShotEstimate, ShotLedger, ShotRecord, Stage, _draw_pauli


CHECKPOINTS = (0, 2, 4)
MC_STANDARD_ERRORS = 6
MC_FLOOR = 1e-12


def reference_states(config, data, hospitals, seed, checkpoints):
    theta = rng(seed, Stream.INITIALIZATION, 0).uniform(-0.5, 0.5, config.angles)
    states, costs = {0: theta.copy()}, []
    for index in range(max(checkpoints)):
        result = run_round(config, data, hospitals, theta, seed, Method.UNIFORM_REFERENCE,
                           round_index=index)
        costs.append(result.summary["total_shots"])
        theta = np.array(result.summary["theta_new"])
        if index + 1 in checkpoints:
            states[index + 1] = theta.copy()
    return states, costs


def _check_pairing(results):
    reference = results[Method.GUARDED].summary
    for result in results.values():
        for field in ("seed", "round_index", "replicate", "theta_old", "batch_digest",
                      "forward_positive_counts", "weights"):
            if result.summary[field] != reference[field]:
                raise RuntimeError(f"unpaired fixed-state input: {field}")
        if result.summary["comparison_budget"] == "matched_overhead" and result.summary["direction"] != reference["direction"]:
            # Only the role of the direction differs across the matched policies.
            direction = dict(result.summary["direction"])
            direction.pop("used_for_allocation")
            expected = dict(reference["direction"])
            expected.pop("used_for_allocation")
            if direction != expected:
                raise RuntimeError("unpaired validation direction")
        if result.pilots is not None and not np.array_equal(result.pilots.positive_counts,
                                                            results[Method.GUARDED].pilots.positive_counts):
            raise RuntimeError("unpaired pilot counts")


def measure_paired(config, data, hospitals, theta, seed, index, repetitions):
    """Complete all decisions and their audited first production draws."""
    cache, results = {}, []
    with simulation_scope() as scope:
        for replicate in range(repetitions + 1):
            group = {
                method: measure_round(
                    scope.new_sampler(), config, data, hospitals, theta, seed, method,
                    round_index=index, replicate=replicate, decision_cache=cache,
                )
                for method in Method
            }
            _check_pairing(group)
            results.append(group)
        stats = asdict(scope.stats)
    actual = sum(result.ledger.total_shots for group in results for result in group.values())
    if (actual != (repetitions + 1) * len(Method) * config.shots_per_round
            or actual != stats["measurement_shots"] or stats["diagnostic_settings"] != 0):
        raise RuntimeError("finite measurement accounting or policy boundary failed")
    return results, stats


def _cosine_angle(a, b):
    if a is None or b is None:
        return None
    return float(np.rad2deg(np.arccos(np.clip(np.dot(a, b), -1, 1))))


def _by_direction(a, shifted, scale, counts):
    if a is None:
        return None
    return float(np.sum(a[None, :, None]**2 * scale * (1 - shifted**2) / counts))


def _interval_audit(summary, shifted, direction, allocation):
    """Check the true coefficients against the box and independently select its corners."""
    if summary is None:
        return None
    q = (1 + shifted.ravel()) / 2
    eps = 64 * np.finfo(float).eps
    probability_coverage = ((summary.probability_lower - eps <= q)
                            & (q <= summary.probability_upper + eps))
    output = {"probability_cells_covered": int(probability_coverage.sum()),
              "family_size": summary.family_size, "probability_family_covered": bool(probability_coverage.all()),
              "protected_cells_covered": None, "protected_family_covered": None,
              "box_bound_violation": False, "covered_guard_violation": False}
    if not summary.direction_defined:
        return output
    w = (1 - shifted.ravel()**2) * summary.gradient_scale_squared * np.tile(
        np.repeat(direction**2, 2), shifted.shape[0],
    )
    margin = eps * summary.U
    covered = (summary.L - margin <= w) & (w <= summary.U + margin)
    shots, reference = np.asarray(allocation["shots"]), np.asarray(allocation["reference"])
    d = 1 / shots - 1 / reference
    actual = float(w @ d)
    lhs = float(np.maximum(summary.U * d, summary.L * d).sum())
    guard = allocation["guard"]
    arithmetic_slack = eps * float(np.sum(summary.U * (1 / shots + 1 / reference)))
    if abs(lhs - guard["worst_change"]) > arithmetic_slack:
        raise RuntimeError("independent robust LHS disagrees with the recorded guard")
    output.update(
        protected_cells_covered=int(covered.sum()), protected_family_covered=bool(covered.all()),
        exact_change_own_reference=actual, robust_lhs=lhs,
        box_bound_violation=bool(covered.all() and actual > lhs + arithmetic_slack),
        covered_guard_violation=bool(covered.all() and guard["passed"]
                                     and actual > guard["tolerance"] + arithmetic_slack),
    )
    return output


def _moment_check(squares, expected):
    measured = float(np.mean(squares))
    se = float(np.std(squares, ddof=1) / np.sqrt(len(squares)))
    tolerance = MC_STANDARD_ERRORS * se + MC_FLOOR
    return {"measured": measured, "theory": float(expected), "standard_error": se,
            "tolerance": tolerance, "passed": bool(abs(measured - expected) <= tolerance)}


def _production_check(result, costs, shifted, residual, moments, client, weights, direction,
                      seed, index, method_index, resamples):
    ledger = ShotLedger()
    contexts = tuple(row.context for row in result.ledger.entries
                     if isinstance(row, ShotRecord) and row.context.stage == Stage.PRODUCTION)
    draws = _draw_pauli((1 + shifted) / 2, costs, rng(seed, Stream.PRODUCTION, index, 2, method_index),
                        ledger, contexts, repetitions=resamples)
    if (ledger.total_shots != resamples * int(costs.sum())
            or [row.actual_shots for row in ledger.entries] != (costs.ravel() * resamples).tolist()
            or any(row.repetitions != resamples for row in ledger.entries)):
        raise RuntimeError("production-only resampling accounting failed")
    count_shape = (resamples, len(client))
    repeated_residual = SharedResidual(ShotEstimate(
        np.broadcast_to(residual.forward.plus_counts, count_shape),
        np.broadcast_to(residual.forward.shots, count_shape),
    ), residual.labels)
    g = estimate_gradient(repeated_residual, ShiftSamples(draws, Stage.PRODUCTION), client, weights)
    errors = g.global_gradient - moments.mean
    trace = _moment_check(np.sum(errors**2, axis=1), np.trace(moments.covariance))
    directional = None if direction is None else _moment_check(
        (errors @ direction)**2, direction @ moments.covariance @ direction,
    )
    return {"repeats": resamples, "actual_shots": ledger.total_shots, "trace": trace,
            "directional": directional, "passed": trace["passed"] and
            (directional is None or directional["passed"])}


def evaluate_state(config, data, hospitals, theta, seed, index, repetitions, resamples):
    started = perf_counter()
    groups, sampler_stats = measure_paired(config, data, hospitals, theta, seed, index, repetitions)
    decision_seconds = perf_counter() - started
    batches = draw_round_batches(config, hospitals, seed, index)
    x = np.concatenate([batch.angles for batch in batches])
    labels = np.concatenate([batch.labels for batch in batches])
    client = np.repeat(np.arange(config.clients), config.batch_size)
    weights = groups[0][Method.GUARDED].summary["weights"]
    c, _, _ = coefficients(client, weights)
    proxy = data.validation.angles[data.validation.labels == 1]
    # This scope starts after the last policy call. Keep the oracle outside measure_paired.
    diagnostic_started = perf_counter()
    with simulation_scope() as scope:
        f = np.asarray(scope.exact.f(x, theta))
        shifted = scope.exact.shifted(x, theta)
        oracle_gradient = scope.exact.loss_gradient(proxy, theta, 1).mean(axis=0)
        exact_stats = asdict(scope.stats)
    oracle_seconds = perf_counter() - diagnostic_started
    oracle_norm = np.linalg.norm(oracle_gradient)
    oracle_direction = oracle_gradient / oracle_norm if oracle_norm > config.direction_threshold else None
    reference_gradient = np.sum(
        (c * (f - labels))[:, None] * (shifted[..., 0] - shifted[..., 1]) / 2, axis=0,
    )

    decisions, errors = [], {method: [] for method in Method}
    for replicate, group in enumerate(groups):
        a_value = group[Method.GUARDED].summary["direction"]["unit"]
        a = None if a_value is None else np.array(a_value)
        residual = group[Method.GUARDED].residual
        shape = shifted.shape
        scale = ((c * residual.values) / 2)[:, None, None]**2
        matched = np.array(group[Method.UNIFORM_REFERENCE].summary["allocation"]["shots"]).reshape(shape)
        practical = np.array(group[Method.PRACTICAL_UNIFORM].summary["allocation"]["shots"]).reshape(shape)
        matched_var = _by_direction(a, shifted, scale, matched)
        practical_var = _by_direction(a, shifted, scale, practical)
        var = scale * (1 - shifted**2)
        for method_index, (method, result) in enumerate(group.items()):
            summary = result.summary
            allocation = summary["allocation"]
            costs = np.array(allocation["shots"]).reshape(shape)
            moments = conditional_covariance(result.residual, shifted, costs, client, weights)
            exact_variance = _by_direction(a, shifted, scale, costs)
            row = {
                "seed": seed, "checkpoint": index, "replicate": replicate,
                "experiment": "fixed_decision" if replicate == 0 else "full_sampling",
                "method": method.value, "batch_digest": summary["batch_digest"],
                "allocation": allocation, "actual_stage_shots": summary["actual_stage_shots"],
                "total_shots": summary["total_shots"], "discarded_shots": summary["discarded_shots"],
                "cache_hit": summary["allocation_cache_hit"],
                "interval_audit": _interval_audit(result.pilots, shifted, a, allocation),
                "estimated_direction": a_value, "direction_angle_to_exact_validation_deg": _cosine_angle(a, oracle_direction),
                "exact_conditional_trace": float(np.trace(moments.covariance)),
                "trace_change_vs_matched_uniform": float(np.sum(var / costs - var / matched)),
                "trace_change_vs_practical_uniform": float(np.sum(var / costs - var / practical)),
                "exact_directional_variance": exact_variance,
                "directional_change_vs_matched_uniform": None if a is None else exact_variance - matched_var,
                "directional_change_vs_practical_uniform": None if a is None else exact_variance - practical_var,
                "offline_oracle_directional_variance": _by_direction(oracle_direction, shifted, scale, costs),
            }
            if replicate == 0:
                row["resampling"] = _production_check(
                    result, costs, shifted, residual, moments, client, weights, a,
                    seed, index, method_index, resamples,
                )
            else:
                errors[method].append(np.asarray(summary["gradient"]) - reference_gradient)
            decisions.append(row)

    full = {}
    for method, values in errors.items():
        errors_array = np.asarray(values)
        bias = errors_array.mean(axis=0)
        squared = np.sum(errors_array**2, axis=1)
        full[method.value] = {
            "bias": bias.tolist(), "bias_norm": float(np.linalg.norm(bias)),
            "bias_standard_error": (errors_array.std(axis=0, ddof=1) / np.sqrt(repetitions)).tolist(),
            "mse": float(squared.mean()), "mse_standard_error": float(squared.std(ddof=1) / np.sqrt(repetitions)),
            "squared_errors": squared,
        }
    fixed_a = decisions[0]["estimated_direction"]
    variation = [_cosine_angle(row["estimated_direction"], fixed_a)
                 for row in decisions if row["method"] == Method.GUARDED and row["replicate"] > 0]
    state = {
        "seed": seed, "checkpoint": index, "theta": theta.tolist(), "weights": weights,
        "exact_minibatch_gradient": reference_gradient.tolist(), "offline_validation_rows": len(proxy),
        "offline_validation_norm": float(oracle_norm), "full_sampling": full,
        "angles_to_fixed_estimate_deg": variation,
        "sampler_stats": sampler_stats, "exact_stats": exact_stats,
        "decision_and_initial_measurement_seconds": decision_seconds,
        "oracle_seconds": oracle_seconds, "total_elapsed_seconds": perf_counter() - started,
    }
    return state, decisions
