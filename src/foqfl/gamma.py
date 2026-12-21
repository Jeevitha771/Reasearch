"""Budgeted uncertainty guard in inverse shot counts."""

from dataclasses import dataclass
from math import floor, isfinite
import warnings

import cvxpy as cp
import numpy as np

from .scheduler import (
    AllocationStatus, InfeasibleInput, _bounds, _box, _round_counts, _vector,
    guard_tolerance, robust_change, trace_objective, uniform_reference,
)


@dataclass(frozen=True)
class GammaAllocation:
    shots: np.ndarray
    reference: np.ndarray
    gamma: float
    gamma_score: float | None
    full_box_score: float | None
    tolerance: float | None
    trace: float
    reference_trace: float
    continuous_trace: float | None
    status: AllocationStatus
    reason: str
    solver_status: str
    dcp: bool | None


def _validate_gamma(gamma, cells):
    if (isinstance(gamma, (bool, np.bool_)) or not isinstance(gamma, (int, float, np.integer, np.floating))
            or not isfinite(gamma) or not 0 <= gamma <= cells):
        raise ValueError("Gamma must be between zero and the number of cells")
    return float(gamma)


def _midradius(lower, upper):
    return lower / 2 + upper / 2, (upper - lower) / 2


def _score(change, midpoint, radius, gamma):
    # This computation is independent of the conic solver's auxiliary variables.
    count = floor(gamma)
    width = np.sort(radius * np.abs(change), axis=-1)[..., ::-1]
    extra = (gamma - count) * width[..., count] if count < width.shape[-1] else 0.0
    return change @ midpoint + width[..., :count].sum(axis=-1) + extra


def gamma_change(shots, reference, lower, upper, gamma):
    """Evaluate the budgeted robust score, including a fractional next term."""
    shots, reference = np.asarray(shots, dtype=float), np.asarray(reference, dtype=float)
    if (shots.ndim != 1 or shots.shape != reference.shape or not len(shots)
            or np.any(shots <= 0) or np.any(reference <= 0)
            or not np.isfinite(shots).all() or not np.isfinite(reference).all()):
        raise ValueError("shots and reference must be finite aligned positive vectors")
    gamma = _validate_gamma(gamma, len(shots))
    midpoint, radius = _midradius(*_box(lower, upper, len(shots)))
    return float(_score(1 / shots - 1 / reference, midpoint, radius, gamma))


def _forces_uniform(reference, lower, upper, gamma):
    # A strictly positive constant vector in the uncertainty set is sufficient
    # by Jensen for an equal reference. Weighted absolute deviations are
    # piecewise linear in the constant, so only endpoints and knots matter.
    if np.ptp(reference):
        return False
    low, high = float(lower.max()), float(upper.min())
    if high <= 0 or low > high:
        return False
    if gamma == len(reference):
        return True
    midpoint, radius = _midradius(lower, upper)
    varying = radius > 0
    candidates = np.unique(np.r_[low, high, midpoint[(low <= midpoint) & (midpoint <= high)]])
    for value in candidates[candidates > 0]:
        if np.sum(np.abs(value - midpoint[varying]) / radius[varying]) <= gamma:
            return True
    return False


def _exchange(counts, v, reference, midpoint, radius, gamma, tolerance, minimum, caps):
    """Try trace-improving integer swaps while preserving the robust score."""
    result = counts.copy()
    for _ in range(8):
        donor, recipient = np.nonzero(
            (result[:, None] > minimum) & (result[None, :] < caps) & ~np.eye(len(v), dtype=bool)
        )
        n, m = result[donor].astype(float), result[recipient].astype(float)
        improvement = v[recipient] / (m * (m + 1)) - v[donor] / (n * (n - 1))
        order = np.argsort(-improvement[improvement > 0], kind="stable")
        donor, recipient = donor[improvement > 0][order], recipient[improvement > 0][order]
        if not len(donor):
            break
        trials = np.broadcast_to(result, (len(donor), len(v))).copy()
        trials[np.arange(len(donor)), donor] -= 1
        trials[np.arange(len(donor)), recipient] += 1
        feasible = np.flatnonzero(_score(1 / trials - 1 / reference, midpoint, radius, gamma) <= tolerance)
        if not len(feasible):
            break
        result = trials[feasible[0]]
    return result


def allocate_gamma(v, total: int, *, lower, upper, gamma, reference=None, minimum: int = 2,
                   maximum=None, direction_defined: bool = True, solver: str = "CLARABEL"):
    """Solve the convex relaxation and return a separately audited integer schedule."""
    v = _vector(v, "v")
    cells = len(v)
    total, minimum, caps = _bounds(total, cells, minimum, maximum)
    gamma = _validate_gamma(gamma, cells)
    if reference is None:
        reference = uniform_reference(total, cells, minimum=minimum, maximum=caps)
    reference = np.asarray(reference)
    if (reference.shape != v.shape or reference.dtype.kind not in "iu"
            or np.any(reference < minimum) or np.any(reference > caps) or sum(map(int, reference)) != total):
        raise InfeasibleInput("reference must meet the exact budget and count bounds")
    reference = reference.copy()
    reference_trace = trace_objective(v, reference)

    if not direction_defined:
        return GammaAllocation(reference, reference, gamma, None, None, None, reference_trace,
                               reference_trace, None, AllocationStatus.UNDEFINED_DIRECTION,
                               "undefined_validation_direction", "not_run", None)

    lower, upper = _box(lower, upper, cells)
    midpoint, radius = _midradius(lower, upper)
    tolerance = guard_tolerance(reference, upper)
    inverse_reference = 1 / reference
    dcp, solver_status, continuous_trace = None, "not_run", None

    def result(shots, status, reason):
        score = float(_score(1 / shots - inverse_reference, midpoint, radius, gamma))
        return GammaAllocation(shots, reference, gamma, score, robust_change(shots, reference, lower, upper),
                               tolerance, trace_objective(v, shots), reference_trace, continuous_trace,
                               status, reason, solver_status, dcp)

    if _forces_uniform(reference, lower, upper, gamma):
        return result(reference, AllocationStatus.FORCED_UNIFORM, "positive_constant_in_uncertainty_set")
    if not v.any():
        return result(reference, AllocationStatus.OPTIMUM_AT_REFERENCE, "zero_trace_objective")

    # Scale inverse counts by the mean count and guard coefficients by max(U).
    # This leaves the feasible set unchanged and makes cone arguments O(1).
    mean = total / cells
    u = cp.Variable(cells, pos=True, name="scaled_inverse_shots")
    z = cp.Variable(nonneg=True, name="threshold")
    y = cp.Variable(cells, nonneg=True, name="excess")
    scale = float(upper.max()) or 1.0
    change = u - mean * inverse_reference
    problem = cp.Problem(cp.Minimize((v / v.max()) @ u), [
        u >= mean / caps, u <= mean / minimum, cp.sum(cp.inv_pos(u)) <= cells,
        (midpoint / scale) @ change + gamma * z + cp.sum(y) <= 0,
        z + y >= cp.multiply(radius / scale, cp.abs(change)),
    ])
    dcp = problem.is_dcp()
    if not dcp:
        raise RuntimeError("inverse shot Gamma problem is not DCP")
    options = {"tol_gap_abs": 1e-10, "tol_gap_rel": 1e-9, "tol_feas": 1e-9,
               "max_iter": 500} if solver == "CLARABEL" else {}
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Solution may be inaccurate")
            problem.solve(solver=solver, **options)
    except (cp.error.SolverError, ValueError, TypeError):
        solver_status = "error"
        return result(reference, AllocationStatus.NUMERICAL_FALLBACK, "solver_error")
    solver_status = str(problem.status)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or u.value is None:
        return result(reference, AllocationStatus.NUMERICAL_FALLBACK, "solver_status_rejected")

    inverse = np.asarray(u.value, dtype=float)
    if not np.isfinite(inverse).all() or np.any(inverse <= 0):
        return result(reference, AllocationStatus.NUMERICAL_FALLBACK, "invalid_inverse_counts")
    continuous = mean / inverse
    count_tol = 1e-7 * total
    if (np.any(continuous < minimum - count_tol) or np.any(continuous > caps + count_tol)
            or continuous.sum() > total + count_tol
            or _score(1 / continuous - inverse_reference, midpoint, radius, gamma) > 1000 * tolerance):
        return result(reference, AllocationStatus.NUMERICAL_FALLBACK, "invalid_continuous_solution")
    continuous_trace = trace_objective(v, continuous)
    continuous = np.clip(continuous, minimum, caps)
    # Extra counts are safe for nonnegative uncertainty coefficients and trace
    # weights. Tighten the relaxed budget before rounding.
    slack = total - continuous.sum()
    room = (caps - continuous) if slack > 0 else (continuous - minimum)
    if slack and room.sum() > 0:
        continuous += slack * room / room.sum()

    best, best_trace = reference, reference_trace
    for fraction in (1., .75, .5, .25, .125, .0625, .03125):
        target = reference + fraction * (continuous - reference)
        candidate = _round_counts(target, v, total, minimum, caps)
        trace = trace_objective(v, candidate)
        if trace < best_trace and _score(1 / candidate - inverse_reference, midpoint, radius, gamma) <= tolerance:
            best, best_trace = candidate, trace
    candidate = _exchange(best, v, reference, midpoint, radius, gamma, tolerance, minimum, caps)
    if (sum(map(int, candidate)) != total or np.any(candidate < minimum) or np.any(candidate > caps)
            or gamma_change(candidate, reference, lower, upper, gamma) > tolerance
            or trace_objective(v, candidate) > reference_trace):
        return result(reference, AllocationStatus.ROUNDING_FALLBACK, "integer_audit_failed")
    if np.array_equal(candidate, reference):
        return result(reference, AllocationStatus.ROUNDING_FALLBACK, "no_verified_integer_improvement")
    return result(candidate, AllocationStatus.GUARDED, "independently_verified_integer")


def allocate_gamma_summary(summary, total: int, *, gamma, **options):
    """Accept the same finite-shot summary interface as the box allocator."""
    return allocate_gamma(summary.trace_point, total, gamma=gamma, lower=summary.L, upper=summary.U,
                          direction_defined=summary.direction_defined, **options)
