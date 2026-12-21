"""One synchronous SGD step with finite measurement accounting."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json

import numpy as np
from numpy.typing import ArrayLike

from .adaptive import CoordinateHistory, variance_observation, within_client_counts
from .config import AdaptiveMethod, BaselineMethod, Method, RunConfig, validate_seed
from .data import PreparedData
from .gradients import SharedResidual, estimate_gradient, sample_forward, sample_shifts
from .partitions import Hospital
from .protection import PilotSummary, laplace_trace_point, sample_protected_direction, summarize_pilots
from .quantum import N_ANGLES, N_QUBITS, SampledCircuit, simulation_scope
from .randomness import Stream, rng
from .sampling import DiscardRecord, ShotLedger, ShotRecord, Stage
from .scheduler import (
    RELATIVE_TRACE_TOLERANCE, AllocationStatus, allocate, guard_tolerance, robust_change,
    static_weighted_counts, trace_objective,
)


@dataclass(frozen=True)
class RoundResult:
    summary: dict
    ledger: ShotLedger
    residual: SharedResidual
    pilots: PilotSummary | None
    history: CoordinateHistory | None = None


def _audit_ledger(ledger, expected, discarded, method, round_index):
    """Match actual records by stage and circuit, independently of sampler batching."""
    stages = {stage.value: 0 for stage in (
        Stage.TRAIN_FORWARD, Stage.VALIDATION_FORWARD, Stage.VALIDATION_SHIFT,
        Stage.PILOT, Stage.PRODUCTION,
    )}
    if any(key[0] == Stage.ACCURACY_FORWARD for key in expected):
        stages[Stage.ACCURACY_FORWARD.value] = 0
    seen, requests, discard_requests = {}, {}, set()
    for entry in ledger.entries:
        if isinstance(entry, DiscardRecord):
            if entry.request not in requests or entry.request in discard_requests:
                raise RuntimeError("invalid discard in round ledger")
            discard_requests.add(entry.request)
            continue
        context = entry.context
        key = (context.stage, context.client, context.example, context.angle, context.sign)
        if (
            context.method != method.value or context.round != round_index
            or key in seen or key not in expected or entry.repetitions != 1
            or entry.actual_shots != entry.shots_per_repeat or entry.actual_shots != expected[key]
            or not 0 <= entry.plus_counts <= entry.actual_shots
            or entry.request in discard_requests
        ):
            raise RuntimeError(f"round ledger mismatch at {key}")
        seen[key] = entry.actual_shots
        stages[context.stage.value] += entry.actual_shots
        if requests.setdefault(entry.request, context.stage) != context.stage:
            raise RuntimeError("measurement request spans multiple stages")
    if seen != expected or len(requests) != len({key[0] for key in expected}):
        raise RuntimeError("missing circuit measurements or repeated measurement stage")
    if {requests[i] for i in discard_requests} != discarded:
        raise RuntimeError("discarded stages do not match the round plan")
    return stages


def _expected_records(config, budget, counts):
    expected = {}
    for site in range(config.clients):
        for example in range(config.batch_size):
            expected[Stage.TRAIN_FORWARD, site, example, None, None] = config.forward_shots
            for angle in range(config.angles):
                for index, sign in enumerate((1, -1)):
                    if budget.pilots:
                        expected[Stage.PILOT, site, example, angle, sign] = config.pilot_shots_per_sign
                    row = site * config.batch_size + example
                    expected[Stage.PRODUCTION, site, example, angle, sign] = int(counts[row, angle, index])
    if budget.direction:
        for example in range(config.proxy_examples):
            expected[Stage.VALIDATION_FORWARD, "proxy-0", example, None, None] = config.proxy_forward_shots
            for angle in range(config.angles):
                for sign in (1, -1):
                    expected[Stage.VALIDATION_SHIFT, "proxy-0", example, angle, sign] = config.proxy_shots_per_sign
    return expected


def _discard_stage(ledger, stage, reason):
    requests = {row.request for row in ledger.entries
                if isinstance(row, ShotRecord) and row.context.stage == stage}
    if len(requests) != 1:
        raise RuntimeError(f"expected one measurement request for {stage}")
    ledger.discard(requests.pop(), reason)


def draw_round_batches(config, hospitals, seed, round_index):
    return tuple(
        site.rows.take(rng(seed, Stream.BATCHES, round_index, i).choice(
            len(site.rows.labels), config.batch_size, replace=False,
        ))
        for i, site in enumerate(hospitals)
    )


def run_round(config: RunConfig, data: PreparedData, hospitals: tuple[Hospital, ...],
              theta: ArrayLike, seed: int, method: Method | AdaptiveMethod | BaselineMethod, *, round_index: int = 0,
              history: CoordinateHistory | None = None) -> RoundResult:
    """Run one round at a supplied shared theta. Hospital order defines cell order."""
    config.budget(method)
    with simulation_scope() as scope:
        result = measure_round(scope.sampled, config, data, hospitals, theta, seed, method,
                               round_index=round_index, history=history)
        if (scope.stats.measurement_shots != config.shots_per_round
                or scope.stats.diagnostic_settings != 0):
            raise RuntimeError("simulator accounting disagrees with the round budget")
        return result


def measure_round(sampled: SampledCircuit, config: RunConfig, data: PreparedData,
                  hospitals: tuple[Hospital, ...], theta: ArrayLike, seed: int,
                  method: Method | AdaptiveMethod | BaselineMethod, *,
                  round_index: int = 0, replicate: int | None = None,
                  decision_cache: dict | None = None, history: CoordinateHistory | None = None) -> RoundResult:
    """Run a round with an empty ledger, optionally reusing scoped probabilities."""
    if sampled.ledger.entries:
        raise ValueError("measure_round requires a fresh sampler ledger")
    if method in tuple(AdaptiveMethod):
        method = AdaptiveMethod(method)
    elif method in tuple(BaselineMethod):
        method = BaselineMethod(method)
    else:
        method = Method(method)
    if method == AdaptiveMethod.COORDINATE_EMA:
        history = history or CoordinateHistory(seed)
    elif history is not None:
        raise ValueError("only coordinate_ema accepts temporal state")
    budget = config.budget(method)
    validate_seed(seed)
    if seed not in config.seeds:
        raise ValueError("seed must appear in the config")
    if type(round_index) is not int or not 0 <= round_index < config.rounds:
        raise ValueError("round_index must be within the configured rounds")
    if (config.qubits, config.angles) != (N_QUBITS, N_ANGLES):
        raise ValueError("the round requires the four-qubit, eight-angle circuit")
    reference = np.asarray(budget.reference(round_index))
    old_theta = np.array(theta, dtype=float, copy=True)
    if old_theta.shape != (N_ANGLES,) or not np.isfinite(old_theta).all():
        raise ValueError("theta must be a finite eight-angle vector")
    old_theta.flags.writeable = False
    sizes = np.array([len(site.rows.labels) for site in hospitals])
    if len(sizes) != config.clients or np.any(sizes < config.batch_size):
        raise ValueError("each configured hospital must be able to supply a full batch")
    weights = sizes / sizes.sum()
    batches = draw_round_batches(config, hospitals, seed, round_index)
    features = np.concatenate([batch.angles for batch in batches])
    labels = np.concatenate([batch.labels for batch in batches])
    client = np.repeat(np.arange(config.clients), config.batch_size)
    mode = {
        Method.GUARDED: "guarded",
        Method.UNIFORM_REFERENCE: "uniform",
        Method.TRACE_REFERENCE: "sqrt",
        Method.PRACTICAL_TRACE: "sqrt",
        Method.PRACTICAL_UNIFORM: "uniform",
        AdaptiveMethod.COORDINATE_EMA: "coordinate_ema",
        AdaptiveMethod.WITHIN_CLIENT: "within_client_trace",
        BaselineMethod.STATIC_WEIGHTED: "static_weighted",
        BaselineMethod.REGULARIZED_TRACE_REFERENCE: "sqrt",
        BaselineMethod.PRACTICAL_REGULARIZED_TRACE: "sqrt",
    }[method]
    measurement = {"method": method.value, "round_index": round_index}
    if replicate is not None:
        measurement["replicate"] = replicate
    discarded = set()
    residual = sample_forward(
        sampled, features, old_theta, labels, config.forward_shots, client, seed, **measurement,
    )
    direction = None
    if budget.direction:
        direction = sample_protected_direction(
            sampled, data, old_theta, seed, **measurement, examples=config.proxy_examples,
            forward_shots=config.proxy_forward_shots, shift_shots=config.proxy_shots_per_sign,
            threshold=config.direction_threshold,
        )
        if mode != "guarded":
            for stage in (Stage.VALIDATION_FORWARD, Stage.VALIDATION_SHIFT):
                _discard_stage(sampled.ledger, stage, "unused by allocator, executed as matched overhead")
                discarded.add(stage)

    pilot_summary = None
    if budget.pilots:
        pilots = sample_shifts(
            sampled, features, old_theta, config.pilot_shots_per_sign, client, seed,
            **measurement, stage=Stage.PILOT,
        )
        pilot_summary = summarize_pilots(residual, pilots, client, weights, direction)
        if mode == "uniform" or (mode == "guarded" and not direction.defined):
            _discard_stage(sampled.ledger, Stage.PILOT, "pilot counts unused by allocation")
            discarded.add(Stage.PILOT)

    # Only the guarded method receives directional bounds. Diagnostics use them below.
    if method in (BaselineMethod.REGULARIZED_TRACE_REFERENCE, BaselineMethod.PRACTICAL_REGULARIZED_TRACE):
        objective = laplace_trace_point(pilot_summary)
    else:
        objective = pilot_summary.trace_point if pilot_summary is not None else np.zeros(budget.cells)
    bounds = {"lower": pilot_summary.L, "upper": pilot_summary.U} if mode == "guarded" else {}
    v = objective if mode != "uniform" else np.zeros(budget.cells)
    direction_defined = direction is not None and direction.defined
    cache_hit = False
    minimum = config.min_production_per_sign
    if method == AdaptiveMethod.COORDINATE_EMA:
        shots = history.counts(budget, config.angles, minimum, seed, round_index)
        status = AllocationStatus.UNGUARDED
        reason = "previous_coordinate_emas" if history.steps else "uniform_initialization"
        solver, solver_status = "largest_remainder", "allocated"
    elif method == AdaptiveMethod.WITHIN_CLIENT:
        shots = within_client_counts(v, budget, config.clients, minimum, round_index)
        status, reason = AllocationStatus.UNGUARDED, "equal_client_quotas"
        solver, solver_status = "bounded_square_root_per_client", "allocated"
    elif method == BaselineMethod.STATIC_WEIGHTED:
        shots = static_weighted_counts(weights, budget.production, budget.cells,
                                       minimum=minimum, round_index=round_index)
        status, reason = AllocationStatus.UNGUARDED, "static_client_weight_quotas"
        solver, solver_status = "proportional_largest_remainder", "allocated"
    else:
        cache_key = (
            mode, minimum, reference.tobytes(), v.tobytes(), direction_defined,
            *(None if bound is None else bound.tobytes() for bound in bounds.values()),
        )
        allocation = None if decision_cache is None else decision_cache.get(cache_key)
        cache_hit = allocation is not None
        if allocation is None:
            allocation = allocate(
                v, budget.production, reference=reference, minimum=minimum, mode=mode,
                direction_defined=direction_defined, **bounds,
            )
            if decision_cache is not None:
                decision_cache[cache_key] = allocation
        shots, status, reason = allocation.shots, allocation.status, allocation.reason
        if method in (BaselineMethod.REGULARIZED_TRACE_REFERENCE, BaselineMethod.PRACTICAL_REGULARIZED_TRACE):
            reason = "laplace_bounded_square_root"
        solver, solver_status = allocation.solver, allocation.solver_status
    if (shots.shape != (budget.cells,) or shots.dtype.kind not in "iu"
            or sum(map(int, shots)) != budget.production
            or np.any(shots < config.min_production_per_sign)):
        raise RuntimeError("allocator returned invalid per-sign production counts")

    guard = {"role": "unavailable", "passed": None, "worst_change": None, "tolerance": None}
    if pilot_summary is not None and pilot_summary.direction_defined:
        change = robust_change(shots, reference, pilot_summary.L, pilot_summary.U)
        tolerance = guard_tolerance(reference, pilot_summary.U)
        guard = {"role": "enforced" if mode == "guarded" else "diagnostic",
                 "passed": change <= tolerance, "worst_change": change, "tolerance": tolerance}
        if mode == "guarded" and not guard["passed"]:
            raise RuntimeError("guarded allocation failed the round guard audit")

    trace = None if pilot_summary is None else trace_objective(objective, shots)
    reference_trace = None if pilot_summary is None else trace_objective(objective, reference)
    if mode == "guarded" and trace > reference_trace * (1 + RELATIVE_TRACE_TOLERANCE):
        raise RuntimeError("guarded allocation worsened the trace point objective")

    counts = shots.reshape(len(features), config.angles, 2)
    production = sample_shifts(sampled, features, old_theta, counts, client, seed, **measurement)
    if not np.array_equal(production.measurements.shots, counts):
        raise RuntimeError("production measurement counts disagree with the allocation")
    stage_shots = _audit_ledger(
        sampled.ledger, _expected_records(config, budget, counts), discarded, method, round_index,
    )
    expected_totals = (budget.forward, budget.direction, budget.pilots, budget.production)
    actual_totals = (
        stage_shots[Stage.TRAIN_FORWARD], stage_shots[Stage.VALIDATION_FORWARD] + stage_shots[Stage.VALIDATION_SHIFT],
        stage_shots[Stage.PILOT], stage_shots[Stage.PRODUCTION],
    )
    if (actual_totals != expected_totals or sum(stage_shots.values()) != config.shots_per_round
            or sampled.ledger.total_shots != config.shots_per_round
            or (direction is not None and direction.measured_shots != actual_totals[1])):
        raise RuntimeError("measured totals disagree with the round budget")

    gradient = estimate_gradient(residual, production, client, weights).global_gradient
    new_theta = old_theta - config.learning_rate * gradient
    fallback_statuses = {
        AllocationStatus.UNDEFINED_DIRECTION, AllocationStatus.NUMERICAL_FALLBACK,
        AllocationStatus.ROUNDING_FALLBACK,
    }
    batch_indices = [batch.indices.tolist() for batch in batches]
    summary = {
        "method": method.value, "seed": seed, "round_index": round_index,
        "measurement_accounting": "actual", "hypothetical": False,
        "comparison_budget": "matched_overhead" if budget.direction else "practical",
        "batch_digest": sha256(json.dumps(batch_indices).encode()).hexdigest(),
        "client_sizes": sizes.tolist(), "weights": weights.tolist(),
        "forward_positive_counts": residual.forward.plus_counts.tolist(),
        "planned_budget": asdict(budget), "actual_stage_shots": stage_shots,
        "total_shots": sum(stage_shots.values()),
        "discarded_shots": sum(stage_shots[stage] for stage in discarded),
        "direction": None if direction is None else {
            "defined": direction.defined, "norm": direction.norm,
            "unit": direction.unit.tolist() if direction.defined else None,
            "fallback_reason": direction.fallback_reason,
            "measured_shots": direction.measured_shots,
            "used_for_allocation": mode == "guarded" and direction.defined,
        },
        "allocation": {
            "mode": mode, "status": status.value, "reason": reason,
            "fallback_reason": reason if status in fallback_statuses else None,
            "solver": solver, "solver_status": solver_status,
            "shots": shots.tolist(), "reference": reference.tolist(),
            "trace_point": trace, "reference_trace_point": reference_trace,
            "guard": guard,
        },
        "replicate": replicate, "allocation_cache_hit": cache_hit,
        "learning_rate": config.learning_rate, "gradient": gradient.tolist(),
        "theta_old": old_theta.tolist(), "theta_new": new_theta.tolist(),
    }
    if history is not None:
        history = history.updated(gradient, variance_observation(residual, production, client, weights))
        summary["history_after"] = asdict(history)
    return RoundResult(summary, sampled.ledger, residual, pilot_summary, history)
