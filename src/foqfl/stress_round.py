"""Audited finite-shot rounds for the opt-in stress experiment."""

from dataclasses import dataclass, replace

import numpy as np

from .config import Method
from .federated import _audit_ledger, _discard_stage, _expected_records
from .gradients import estimate_gradient, sample_forward, sample_shifts
from .protection import DirectionEstimate, sample_protected_direction, summarize_pilots
from .sampling import Stage
from .scheduler import allocate, allocate_summary, robust_change
from .stress_noise import READOUT_NOISE


METHODS = (Method.GUARDED, Method.UNIFORM_REFERENCE, Method.PRACTICAL_UNIFORM)


@dataclass(frozen=True)
class CachedDirection:
    measured_at: int
    estimate: DirectionEstimate


def budget_at(config, method, index, cadence):
    if method not in METHODS or cadence not in (1, 5) or not 0 <= index < config.rounds:
        raise ValueError("invalid stress method, refresh cadence or round")
    plan = config.budget(method)
    if index % cadence and plan.direction:
        plan = replace(plan, direction=0, production=plan.production + plan.direction)
    if plan.production < config.min_production_per_sign * plan.cells:
        raise ValueError("stress plan lacks minimum production counts")
    return plan


def measure_stress_round(sampled, config, method, proxy_data, batch, theta, seed, index, cadence, cache):
    if sampled.ledger.entries:
        raise ValueError("stress round requires a fresh ledger")
    budget = budget_at(config, method, index, cadence)
    x, labels, client, weights = batch
    options = dict(method=method.value, round_index=index, noise=READOUT_NOISE)
    discarded = set()
    residual = sample_forward(sampled, x, theta, labels, config.forward_shots, client, seed, **options)

    if budget.direction:
        estimate = sample_protected_direction(
            sampled, proxy_data, theta, seed, **options, examples=config.proxy_examples,
            forward_shots=config.proxy_forward_shots, shift_shots=config.proxy_shots_per_sign,
            threshold=config.direction_threshold,
        )
        if estimate.measured_shots != budget.direction:
            raise RuntimeError("direction refresh cost mismatch")
        cache = CachedDirection(index, estimate)
        if method == Method.UNIFORM_REFERENCE:
            for stage in (Stage.VALIDATION_FORWARD, Stage.VALIDATION_SHIFT):
                _discard_stage(sampled.ledger, stage, "matched direction overhead")
                discarded.add(stage)
    if method != Method.PRACTICAL_UNIFORM:
        if cache is None or cache.measured_at != index - index % cadence:
            raise ValueError("missing or mismatched cached direction")
    elif cache is not None:
        raise ValueError("practical uniform has no direction cache")
    direction = None if cache is None else cache.estimate
    reference = np.asarray(budget.reference(index))
    summary = None
    if budget.pilots:
        pilots = sample_shifts(sampled, x, theta, config.pilot_shots_per_sign, client, seed,
                               **options, stage=Stage.PILOT)
        summary = summarize_pilots(residual, pilots, client, weights, direction)
        if method != Method.GUARDED or not direction.defined:
            _discard_stage(sampled.ledger, Stage.PILOT, "unused pilot outcomes")
            discarded.add(Stage.PILOT)
    if method == Method.GUARDED:
        result = allocate_summary(summary, budget.production, reference=reference,
                                  minimum=config.min_production_per_sign)
        if direction.defined and robust_change(result.shots, reference, summary.L, summary.U) > result.guard_tolerance:
            raise RuntimeError("stress schedule violated its box guard")
    else:
        result = allocate(np.zeros(budget.cells), budget.production, reference=reference,
                          minimum=config.min_production_per_sign, mode="uniform")
    counts = result.shots.reshape(len(x), config.angles, 2)
    if counts.sum() != budget.production or np.min(counts) < config.min_production_per_sign:
        raise RuntimeError("invalid stress production count")
    production = sample_shifts(sampled, x, theta, counts, client, seed, **options)
    if not np.array_equal(counts, production.measurements.shots):
        raise RuntimeError("measured production differs from planned allocation")
    stages = _audit_ledger(sampled.ledger, _expected_records(config, budget, counts), discarded, method, index)
    if sampled.ledger.total_shots != config.shots_per_round or sum(stages.values()) != config.shots_per_round:
        raise RuntimeError("stress shots do not match the declared budget")
    gradient = estimate_gradient(residual, production, client, weights).global_gradient
    new_theta = theta - config.learning_rate * gradient
    return new_theta, cache, {
        "actual_stage_shots": stages, "total_shots": sampled.ledger.total_shots,
        "discarded_shots": sampled.ledger.summary()["discarded_shots"],
        "direction_age": None if cache is None else index - cache.measured_at,
        "direction_source_round": None if cache is None else cache.measured_at,
        "direction_defined": None if direction is None else direction.defined,
        "direction_unit": None if direction is None or not direction.defined else direction.unit.tolist(),
        "direction_refreshed": bool(budget.direction),
        "status": result.status, "reason": result.reason,
        "production_counts": result.shots.tolist(), "matched_uniform_counts": reference.tolist(),
        "budget": budget.production, "guard_score": result.worst_change,
    }, residual, gradient
