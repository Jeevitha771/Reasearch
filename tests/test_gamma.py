from itertools import permutations, product

import numpy as np
import pytest

from foqfl.gamma import allocate_gamma, gamma_change
from foqfl.scheduler import AllocationStatus, allocate, robust_change, trace_objective


def test_scores_at_gamma_endpoints_for_identical_schedules():
    lower = np.array([0.05, 0.60, 0.1])
    upper = np.array([0.85, 0.95, 0.6])
    reference = np.array([8, 8, 8])
    for a, b in product(range(2, 21), repeat=2):
        if 24 - a - b < 2:
            continue
        shots = np.array([a, b, 24 - a - b])
        delta = 1 / shots - 1 / reference
        assert gamma_change(shots, reference, lower, upper, 0) == pytest.approx((lower + upper) @ delta / 2)
        assert gamma_change(shots, reference, lower, upper, 3) == pytest.approx(
            robust_change(shots, reference, lower, upper), abs=1e-15,
        )


def test_fractional_gamma_against_uncertainty_vertices():
    shots = np.array([5, 10, 25])
    reference = np.array([13, 14, 13])
    lo, hi = np.array([.1, .2, .3]), np.array([.5, .6, .9])
    d = 1 / shots - 1 / reference
    midpoint, radius = (lo + hi) / 2, (hi - lo) / 2
    vertices = set(permutations([1, .5, 0]))
    scores = [d @ (midpoint + radius * magnitudes * signs)
              for magnitudes in vertices for signs in product((-1, 1), repeat=3)]
    assert gamma_change(shots, reference, lo, hi, 1.5) == pytest.approx(max(scores))


@pytest.mark.parametrize("gamma", [0., 0.5, 1.5, 3.])
@pytest.mark.parametrize("v, lo, hi, caps", [
    ([1, 9, 4], [0, .05, .85], [.2, .6, 1.], [9, 9, 9]),
    ([4, 13, 1], [.15, .6, .4], [.45, .8, .55], [5, 6, 7]),
])
def test_gamma_small_integer_allocations_against_exhaustive_optimum(gamma, v, lo, hi, caps):
    result = allocate_gamma(v, 12, lower=lo, upper=hi, gamma=gamma, maximum=caps)
    assert result.dcp and result.solver_status in ("optimal", "optimal_inaccurate")
    assert result.status != AllocationStatus.NUMERICAL_FALLBACK
    feasible = []
    for counts in product(*(range(2, cap + 1) for cap in caps)):
        if sum(counts) == 12 and gamma_change(counts, result.reference, lo, hi, gamma) <= result.tolerance:
            feasible.append(trace_objective(v, counts))
    # The tighter capped fixture has exactly one feasible integer point once
    # Gamma reaches 1.5. The other cases exercise an actual choice of schedule.
    if caps == [5, 6, 7] and gamma >= 1.5:
        assert feasible == [result.reference_trace]
    else:
        assert len(feasible) > 1
    assert result.continuous_trace <= min(feasible) + 1e-7
    assert result.trace == pytest.approx(min(feasible), abs=1e-14)
    assert sum(result.shots) == 12 and np.all(result.shots >= 2) and np.all(result.shots <= caps)
    assert result.gamma_score <= result.tolerance
    if gamma == 3:
        reference_result = allocate(v, 12, lower=lo, upper=hi, maximum=caps)
        for schedule in (result.shots, reference_result.shots):
            assert gamma_change(schedule, result.reference, lo, hi, gamma) == pytest.approx(
                robust_change(schedule, result.reference, lo, hi),
            )


def test_zero_guard_allows_slack_with_capped_objective():
    result = allocate_gamma([0, 1, 0], 19, lower=[0, 0, 0], upper=[0, 0, 0], gamma=1.5,
                            maximum=[9, 5, 9])
    assert result.dcp and result.shots[1] == 5 and sum(result.shots) == 19
    assert result.gamma_score == result.full_box_score == 0


def test_uniform_certificate_and_undefined_direction_and_solver_failure():
    forced = allocate_gamma([1, 9], 100, lower=[.1, .3], upper=[.5, .8], gamma=2)
    assert forced.status == AllocationStatus.FORCED_UNIFORM
    np.testing.assert_array_equal(forced.shots, [50, 50])
    undefined = allocate_gamma([1, 9], 99, lower=None, upper=None, gamma=1, direction_defined=False)
    assert undefined.status == AllocationStatus.UNDEFINED_DIRECTION
    assert undefined.gamma_score is None and undefined.full_box_score is None
    failed = allocate_gamma([1, 9], 100, lower=[0, .5], upper=[.1, .8], gamma=1, solver="UNAVAILABLE")
    assert failed.status == AllocationStatus.NUMERICAL_FALLBACK
    assert failed.dcp and failed.gamma_score == 0


@pytest.mark.parametrize("gamma", [-1, 2.01, np.nan, np.inf, True])
def test_reject_invalid_gamma(gamma):
    with pytest.raises(ValueError, match="Gamma"):
        allocate_gamma([1, 9], 100, lower=[0, .5], upper=[.1, .8], gamma=gamma)
