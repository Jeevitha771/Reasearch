"""Count-only shot allocation with independent float64 feasibility audits."""

from dataclasses import asdict, dataclass
from enum import StrEnum
from time import perf_counter
import warnings

import cvxpy as cp
import numpy as np
from numpy.typing import ArrayLike

from .protection import PilotSummary


RELATIVE_GUARD_TOLERANCE = 1e-10
RELATIVE_TRACE_TOLERANCE = 1e-10
MAX_EXCHANGES = 200


class InfeasibleInput(ValueError):
    status = "infeasible_input"


class AllocationStatus(StrEnum):
    UNIFORM_REFERENCE = "uniform_reference"
    UNGUARDED = "unguarded"
    GUARDED = "guarded"
    FORCED_UNIFORM = "forced_uniform"
    OPTIMUM_AT_REFERENCE = "optimum_at_reference"
    UNDEFINED_DIRECTION = "undefined_direction"
    NUMERICAL_FALLBACK = "numerical_fallback"
    ROUNDING_FALLBACK = "rounding_fallback"


@dataclass(frozen=True)
class Allocation:
    shots: np.ndarray
    reference: np.ndarray
    status: AllocationStatus
    reason: str
    trace: float
    reference_trace: float
    worst_change: float | None
    guard_tolerance: float | None
    continuous: np.ndarray | None
    continuous_objective: float | None
    lower_bound: float
    solver: str
    solver_status: str
    dcp: bool | None
    elapsed_seconds: float

    def __post_init__(self):
        for name in ("shots", "reference", "continuous"):
            value = getattr(self, name)
            if value is not None:
                value = np.array(value, copy=True)
                value.flags.writeable = False
                object.__setattr__(self, name, value)

    def to_dict(self):
        result = asdict(self)
        for key in ("shots", "reference", "continuous"):
            if result[key] is not None:
                result[key] = result[key].tolist()
        return result


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    if value > np.iinfo(np.int64).max:
        raise ValueError(f"{name} is too large")
    return int(value)


def _bounds(total, cells, minimum, maximum):
    total, cells = _integer(total, "total"), _integer(cells, "cells")
    minimum = _integer(minimum, "minimum")
    if total < cells * minimum:
        raise InfeasibleInput(f"budget {total} requires at least {cells * minimum} shots")
    natural_cap = total - (cells - 1) * minimum
    if maximum is None:
        caps = np.full(cells, natural_cap, dtype=np.int64)
    else:
        raw = np.asarray(maximum)
        if raw.dtype.kind not in "iu" or np.any(raw > np.iinfo(np.int64).max):
            raise ValueError("maximum counts must be integers")
        try:
            caps = np.minimum(np.broadcast_to(raw, (cells,)), natural_cap).astype(np.int64)
        except ValueError as exc:
            raise ValueError("maximum must be scalar or match the cell count") from exc
    if np.any(caps < minimum) or sum(map(int, caps)) < total:
        raise InfeasibleInput("caps cannot accommodate the budget and minimum counts")
    return total, minimum, caps


def uniform_reference(total: int, cells: int, *, minimum: int = 2,
                      maximum: ArrayLike | None = None, round_index: int = 0) -> np.ndarray:
    total, minimum, caps = _bounds(total, cells, minimum, maximum)
    if type(round_index) is not int or round_index < 0:
        raise ValueError("round_index must be a nonnegative integer")
    counts = np.full(cells, minimum, dtype=np.int64)
    left = total - cells * minimum
    while left:
        eligible = np.flatnonzero(counts < caps)
        increment = left // len(eligible)
        if increment:
            added = np.minimum(caps[eligible] - counts[eligible], increment)
            counts[eligible] += added
            left -= sum(map(int, added))
        else:
            # Rotate the deterministic remainder in global cell order.
            start = (round_index * left) % cells
            ordered = [i for i in np.roll(np.arange(cells), -start) if counts[i] < caps[i]]
            counts[ordered[:left]] += 1
            left = 0
    return counts


def _vector(value, name, length=None):
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real coefficient vector")
    value = np.array(value, dtype=np.float64, copy=True)
    if value.ndim != 1 or not len(value) or not np.isfinite(value).all() or np.any(value < 0):
        raise ValueError(f"{name} must be a finite nonnegative nonempty vector")
    if length is not None and len(value) != length:
        raise ValueError(f"{name} length must match v")
    return value


def _box(lower, upper, size):
    lower, upper = _vector(lower, "L", size), _vector(upper, "U", size)
    if np.any(lower > upper):
        raise ValueError("intervals require L <= U")
    return lower, upper


def robust_change(shots: ArrayLike, reference: ArrayLike,
                  lower: ArrayLike, upper: ArrayLike) -> float:
    """Float64 endpoint selection independent of the CVXPY expression."""
    shots, reference = np.asarray(shots, np.float64), np.asarray(reference, np.float64)
    if (shots.ndim != 1 or shots.shape != reference.shape or not len(shots)
            or not np.isfinite(shots).all() or not np.isfinite(reference).all()
            or np.any(shots <= 0) or np.any(reference <= 0)):
        raise ValueError("shots and reference must be finite aligned positive vectors")
    lower, upper = _box(lower, upper, len(shots))
    d = np.reciprocal(shots) - np.reciprocal(reference)
    return float(np.sum(np.where(d >= 0, upper, lower) * d, dtype=np.float64))


def guard_tolerance(reference, upper):
    scale = float(np.sum(np.asarray(upper, np.float64) / np.asarray(reference, np.float64)))
    return RELATIVE_GUARD_TOLERANCE * scale


def trace_objective(v, shots):
    return float(np.sum(np.asarray(v, np.float64) / np.asarray(shots, np.float64), dtype=np.float64))


def _sqrt_continuous(v, total, minimum, caps):
    """Water filling with lower/cap bounds, including zero coefficients."""
    positive = v > 0
    counts = np.full(len(v), float(minimum))
    if not positive.any():
        return uniform_reference(total, len(v), minimum=minimum, maximum=caps).astype(float)
    capacity = sum(map(int, caps[positive])) + minimum * int((~positive).sum())
    if total >= capacity:
        counts[positive] = caps[positive]
        if (~positive).any():
            counts[~positive] = uniform_reference(
                total - sum(map(int, caps[positive])), int((~positive).sum()),
                minimum=minimum, maximum=caps[~positive],
            )
        return counts
    logs = np.log(v[positive]) / 2
    lo = float(np.min(logs - np.log(caps[positive])) - 2)
    hi = float(np.max(logs - np.log(minimum)) + 2)
    for _ in range(160):
        midpoint = (lo + hi) / 2
        counts[positive] = np.exp(np.clip(logs - midpoint, np.log(minimum), np.log(caps[positive])))
        if counts.sum() > total:
            lo = midpoint
        else:
            hi = midpoint
    return counts


def _round_counts(continuous, v, total, minimum, caps):
    counts = np.clip(np.floor(continuous), minimum, caps).astype(np.int64)
    remaining = total - sum(map(int, counts))
    while remaining > 0:
        possible = counts < caps
        benefit = np.where(possible, v / (counts.astype(float) * (counts + 1.0)), -np.inf)
        chosen = int(np.argmax(benefit))
        counts[chosen] += 1
        remaining -= 1
    while remaining < 0:
        possible = counts > minimum
        cost = np.full(len(v), np.inf)
        cost[possible] = v[possible] / (counts[possible].astype(float) * (counts[possible] - 1.0))
        counts[int(np.argmin(cost))] -= 1
        remaining += 1
    return counts


def _dual_bound(v, w, reference, multiplier, equality_dual, minimum, caps):
    """Lagrangian lower bound using any box point w, lambda>=0 and real equality dual."""
    if not np.isfinite(multiplier) or not np.isfinite(equality_dual) or multiplier < 0:
        return -np.inf
    a = v + multiplier * w
    s = caps.astype(float)
    if equality_dual > 0:
        s = np.clip(np.sqrt(a / equality_dual), minimum, caps)
    components = a / s + equality_dual * s
    constant = equality_dual * float(np.sum(reference)) + multiplier * float(np.sum(w / reference))
    raw = float(components.sum() - constant)
    error = 256 * np.finfo(float).eps * (float(np.sum(np.abs(components))) + abs(constant))
    return raw - error


def _redistribute(reference, v, lower, upper, minimum, caps, tolerance):
    """Monotone feasible single-shot exchanges from the integer reference, bounded work."""
    current = reference.copy()
    for _ in range(MAX_EXCHANGES):
        best, best_gain = None, 0.0
        for donor in np.flatnonzero(current > minimum):
            loss = v[donor] / (float(current[donor]) * (current[donor] - 1.0))
            for recipient in np.flatnonzero(current < caps):
                if donor == recipient:
                    continue
                gain = v[recipient] / (float(current[recipient]) * (current[recipient] + 1.0)) - loss
                if gain <= best_gain:
                    continue
                candidate = current.copy()
                candidate[donor] -= 1
                candidate[recipient] += 1
                if robust_change(candidate, reference, lower, upper) <= tolerance:
                    best, best_gain = candidate, gain
        if best is None:
            break
        current = best
    return current


def allocate(v: ArrayLike, total: int, *, lower: ArrayLike | None = None,
             upper: ArrayLike | None = None, reference: ArrayLike | None = None,
             minimum: int = 2, maximum: ArrayLike | None = None, mode: str = "guarded",
             direction_defined: bool = True, solver: str = "CLARABEL",
             solver_options: dict | None = None) -> Allocation:
    started = perf_counter()
    v = _vector(v, "v")
    total, minimum, caps = _bounds(total, len(v), minimum, maximum)
    if mode not in ("uniform", "sqrt", "guarded"):
        raise ValueError("mode must be uniform, sqrt or guarded")
    if reference is None:
        reference = uniform_reference(total, len(v), minimum=minimum, maximum=caps)
    else:
        raw = np.asarray(reference)
        if raw.dtype.kind not in "iu" or raw.shape != v.shape:
            raise ValueError("reference must be an integer vector matching v")
        if np.any(raw < minimum) or np.any(raw > caps) or sum(map(int, raw)) != total:
            raise InfeasibleInput("reference violates the total, minimum or cap")
        reference = raw.astype(np.int64).copy()
    if (lower is None) != (upper is None):
        raise ValueError("supply both L and U")
    box = None if lower is None else _box(lower, upper, len(v))
    if mode == "guarded" and direction_defined and box is None:
        raise ValueError("guarded allocation requires L and U")
    reference_trace = trace_objective(v, reference)
    if not np.isfinite(reference_trace):
        raise ValueError("trace scale is too large")
    trace_tol = RELATIVE_TRACE_TOLERANCE * reference_trace
    tolerance = None if box is None else guard_tolerance(reference, box[1])
    sqrt_continuous = _sqrt_continuous(v, total, minimum, caps)
    # The unguarded relaxation is also a lower bound for the guarded problem.
    unguarded_bound = trace_objective(v, sqrt_continuous)
    lower_bound = max(0.0, unguarded_bound * (1 - 1e-12))

    def result(shots, status, reason, *, continuous=None, continuous_objective=None,
               used_solver="none", solver_status="not_run", dcp=None, bound=None):
        return Allocation(
            shots, reference, status, reason, trace_objective(v, shots), reference_trace,
            None if box is None else robust_change(shots, reference, *box), tolerance,
            continuous, continuous_objective, lower_bound if bound is None else bound,
            used_solver, solver_status, dcp, perf_counter() - started,
        )

    if mode == "uniform":
        return result(reference, AllocationStatus.UNIFORM_REFERENCE, "requested_reference")
    if mode == "guarded" and not direction_defined:
        return result(reference, AllocationStatus.UNDEFINED_DIRECTION, "undefined_validation_direction")
    if mode == "sqrt":
        rounded = _round_counts(sqrt_continuous, v, total, minimum, caps)
        return result(rounded, AllocationStatus.UNGUARDED, "bounded_square_root",
                      continuous=sqrt_continuous, continuous_objective=unguarded_bound,
                      used_solver="analytic", solver_status="optimal")
    lower, upper = box
    # Positive common overlap is sufficient only for an exactly equal reference.
    if np.all(reference == reference[0]) and np.min(upper) > 0 and np.max(lower) <= np.min(upper):
        return result(reference, AllocationStatus.FORCED_UNIFORM, "equal_reference_positive_overlap",
                      continuous=reference.astype(float), continuous_objective=reference_trace,
                      bound=reference_trace, used_solver="theorem", solver_status="optimal")
    balanced = int(reference.max()) - int(reference.min()) <= 1
    if not np.any(v):
        return result(reference, AllocationStatus.OPTIMUM_AT_REFERENCE, "zero_trace_objective",
                      continuous=reference.astype(float), continuous_objective=0.0,
                      bound=0.0, used_solver="analytic", solver_status="optimal")
    if np.all(v == v[0]) and balanced:
        return result(reference, AllocationStatus.OPTIMUM_AT_REFERENCE, "balanced_integer_reference_optimum",
                      used_solver="analytic", solver_status="optimal")
    if np.max(np.abs(sqrt_continuous - reference)) < 1e-9:
        return result(reference, AllocationStatus.OPTIMUM_AT_REFERENCE, "unconstrained_optimum_at_reference",
                      continuous=sqrt_continuous, continuous_objective=unguarded_bound,
                      used_solver="analytic", solver_status="optimal")
    if not np.any(upper):
        rounded = _round_counts(sqrt_continuous, v, total, minimum, caps)
        return result(rounded, AllocationStatus.GUARDED, "zero_guard_coefficients",
                      continuous=sqrt_continuous, continuous_objective=unguarded_bound,
                      used_solver="analytic", solver_status="optimal")

    # Direct positive shot variables. Products are elementwise, including both guard branches.
    s = cp.Variable(len(v), pos=True, name="shots")
    objective_scale = float(total / len(v)) / float(np.max(v))
    guard_scale = float(total / len(v)) / float(np.max(upper))
    # inv_pos(s/mean)/mean equals inv_pos(s), with better-scaled cone arguments.
    mean_count = total / len(v)
    inverse = cp.inv_pos(s / mean_count) / mean_count
    d = inverse - 1 / reference.astype(float)
    objective = cp.Minimize(cp.sum(cp.multiply(v / np.max(v), inverse)) * mean_count)
    equality = cp.sum(s) == total
    guard = cp.sum(cp.maximum(cp.multiply(upper / np.max(upper), d),
                              cp.multiply(lower / np.max(upper), d))) * (total / len(v)) <= 0
    problem = cp.Problem(objective, [equality, s >= minimum, s <= caps, guard])
    dcp = problem.is_dcp()
    if not dcp:
        raise RuntimeError("guarded shot problem is not DCP")
    options = {"tol_gap_abs": 1e-10, "tol_gap_rel": 1e-9, "tol_feas": 1e-9, "max_iter": 500} if solver == "CLARABEL" else {}
    options.update(solver_options or {})
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            problem.solve(solver=solver, **options)
    except (cp.error.SolverError, ValueError, TypeError) as exc:
        return result(reference, AllocationStatus.NUMERICAL_FALLBACK, f"solver_error: {exc}",
                      used_solver=solver, solver_status="error", dcp=dcp)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or s.value is None:
        return result(reference, AllocationStatus.NUMERICAL_FALLBACK, "solver_status_rejected",
                      used_solver=solver, solver_status=str(problem.status), dcp=dcp)
    continuous = np.asarray(s.value, dtype=np.float64)
    count_tol = 1e-7 * max(1, total)
    if (not np.isfinite(continuous).all() or np.any(continuous <= 0) or np.any(continuous < minimum - count_tol)
            or np.any(continuous > caps + count_tol) or abs(float(continuous.sum()) - total) > count_tol):
        return result(reference, AllocationStatus.NUMERICAL_FALLBACK, "invalid_continuous_counts",
                      used_solver=solver, solver_status=str(problem.status), dcp=dcp)
    continuous_objective = trace_objective(v, continuous)
    continuous_guard = robust_change(continuous, reference, lower, upper)
    if continuous_guard > 1e-7 * float(np.sum(upper / reference)):
        return result(reference, AllocationStatus.NUMERICAL_FALLBACK, "continuous_guard_violation",
                      continuous=continuous, continuous_objective=continuous_objective,
                      used_solver=solver, solver_status=str(problem.status), dcp=dcp)
    change = 1 / continuous - 1 / reference
    w = np.where(change >= 0, upper, lower)
    lam = max(0.0, float(guard.dual_value) * guard_scale / objective_scale)
    mu = float(equality.dual_value) / objective_scale
    bound = max(lower_bound, _dual_bound(v, w, reference, lam, mu, minimum, caps))

    candidates = []
    for fraction in (1.0, 0.75, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0):
        target = reference + fraction * (continuous - reference)
        candidate = _round_counts(target, v, total, minimum, caps)
        if (robust_change(candidate, reference, lower, upper) <= tolerance
                and trace_objective(v, candidate) <= reference_trace + trace_tol):
            candidates.append(candidate)
    if min(trace_objective(v, value) for value in candidates) >= reference_trace - trace_tol:
        candidates.append(_redistribute(reference, v, lower, upper, minimum, caps, tolerance))
    candidate = min(candidates, key=lambda value: trace_objective(v, value))
    valid = (
        candidate.dtype.kind in "iu" and sum(map(int, candidate)) == total
        and np.all(candidate >= minimum) and np.all(candidate <= caps)
        and robust_change(candidate, reference, lower, upper) <= tolerance
        and trace_objective(v, candidate) <= reference_trace + trace_tol
    )
    if not valid:
        return result(reference, AllocationStatus.ROUNDING_FALLBACK, "integer_audit_failed",
                      continuous=continuous, continuous_objective=continuous_objective,
                      used_solver=solver, solver_status=str(problem.status), dcp=dcp, bound=bound)
    if np.array_equal(candidate, reference):
        status = (AllocationStatus.OPTIMUM_AT_REFERENCE if reference_trace - bound <= trace_tol
                  else AllocationStatus.ROUNDING_FALLBACK)
        reason = ("relaxation_bound_at_reference" if status == AllocationStatus.OPTIMUM_AT_REFERENCE
                  else "no_verified_integer_improvement")
    else:
        status, reason = AllocationStatus.GUARDED, "independently_verified_integer"
    return result(candidate, status, reason, continuous=continuous,
                  continuous_objective=continuous_objective, used_solver=solver,
                  solver_status=str(problem.status), dcp=dcp, bound=bound)


def allocate_summary(summary: PilotSummary, total: int, **options) -> Allocation:
    """Future scheduling entry point. Receives count summaries without circuit access."""
    return allocate(summary.trace_point, total, lower=summary.L, upper=summary.U,
                    direction_defined=summary.direction_defined, **options)


def _proportional_quotas(weights: np.ndarray, total: int, lower: np.ndarray,
                         upper: np.ndarray, round_index: int) -> np.ndarray:
    """Bounded proportional client quotas with deterministic largest-remainder rounding."""
    clients = len(weights)
    target = np.zeros(clients, dtype=np.float64)
    active = np.ones(clients, dtype=bool)
    remaining = float(total)
    # Iteratively clamp clients hitting lower or upper bounds and renormalize active weights.
    while True:
        w = weights[active]
        raw = remaining * (w / w.sum())
        low_hit = raw < lower[active]
        high_hit = raw > upper[active]
        if not low_hit.any() and not high_hit.any():
            target[active] = raw
            break
        active_idx = np.flatnonzero(active)
        if low_hit.any():
            clamped = active_idx[low_hit]
            target[clamped] = lower[clamped]
            remaining -= float(lower[clamped].sum())
            active[clamped] = False
        if high_hit.any():
            clamped = active_idx[high_hit]
            target[clamped] = upper[clamped]
            remaining -= float(upper[clamped].sum())
            active[clamped] = False
        if not active.any():
            break

    quotas = np.clip(np.floor(target), lower, upper).astype(np.int64)
    left = total - sum(map(int, quotas))
    if left > 0:
        frac = target - np.floor(target)
        # Rotate tie-breaking deterministically across rounds in client order.
        order = np.roll(np.arange(clients), -(round_index % clients))
        eligible = [int(i) for i in order if quotas[i] < upper[i]]
        eligible.sort(key=lambda i: -frac[i])
        for i in eligible[:left]:
            quotas[i] += 1
    elif left < 0:
        frac = target - np.floor(target)
        order = np.roll(np.arange(clients), -(round_index % clients))
        eligible = [int(i) for i in order if quotas[i] > lower[i]]
        eligible.sort(key=lambda i: frac[i])
        for i in eligible[:-left]:
            quotas[i] -= 1
    return quotas


def static_weighted_counts(weights: ArrayLike, total: int, cells: int, *,
                           minimum: int = 2, maximum: ArrayLike | None = None,
                           round_index: int = 0) -> np.ndarray:
    """Allocate production shots proportionally to client weights p_i, uniform within each client.

    Uses only known positive client sample weights summing to 1. Never uses pilot
    outcomes, forward residuals, or protected-direction estimates.
    """
    if type(round_index) is not int or round_index < 0:
        raise ValueError("round_index must be a nonnegative integer")
    raw_w = np.asarray(weights)
    if raw_w.dtype.kind not in "iuf":
        raise ValueError("weights must be a real vector")
    w = np.array(weights, dtype=np.float64, copy=True)
    if (w.ndim != 1 or not len(w) or not np.isfinite(w).all()
            or np.any(w <= 0) or not np.isclose(w.sum(), 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError("weights must be positive, finite, and sum to one")
    total, minimum, caps = _bounds(total, cells, minimum, maximum)
    clients = len(w)
    if cells % clients != 0:
        raise ValueError("cells must divide evenly across clients")
    cells_per_client = cells // clients
    cap_matrix = caps.reshape(clients, cells_per_client)
    lower_q = np.full(clients, cells_per_client * minimum, dtype=np.int64)
    upper_q = np.array([sum(map(int, row)) for row in cap_matrix], dtype=np.int64)
    quotas = _proportional_quotas(w, total, lower_q, upper_q, round_index)
    groups = [
        uniform_reference(int(quota), cells_per_client, minimum=minimum,
                          maximum=cap_matrix[i], round_index=round_index)
        for i, quota in enumerate(quotas)
    ]
    counts = np.concatenate(groups).astype(np.int64)
    if sum(map(int, counts)) != total or np.any(counts < minimum) or np.any(counts > caps):
        raise RuntimeError("static weighted allocation violated budget or bound constraints")
    return counts

