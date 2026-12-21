from itertools import product

import cvxpy as cp
import numpy as np
import pytest

from foqfl.scheduler import (
    AllocationStatus, InfeasibleInput, allocate, guard_tolerance, robust_change,
    trace_objective, uniform_reference,
)


def test_reject_accept_guard_fixtures():
    assert robust_change([25, 75], [50, 50], [0.05, 0.60], [0.85, 0.95]) == pytest.approx(0.013)
    assert robust_change([40, 60], [50, 50], [0.05, 0.60], [0.25, 0.95]) == pytest.approx(-0.00075)


def test_main_trace_fixture():
    v, lower, upper = [4, 16, 1], [0, 0, 1], [0, 0, 1]
    assert robust_change([34, 69, 17], [40, 40, 40], lower, upper) > 0
    assert robust_change([27, 53, 40], [40, 40, 40], lower, upper) == 0
    assert trace_objective(v, [27, 53, 40]) == pytest.approx(0.47503494060097834)
    result = allocate(v, 120, lower=lower, upper=upper)
    assert result.status == AllocationStatus.GUARDED
    assert result.trace < result.reference_trace
    assert result.worst_change <= result.guard_tolerance
    assert result.dcp and result.solver_status == "optimal"
    assert result.lower_bound == pytest.approx(0.475, abs=1e-7)
    assert result.continuous_objective == pytest.approx(0.475, abs=1e-7)
    assert sum(result.shots) == 120 and min(result.shots) >= 2


def test_uniform_statuses_are_distinct():
    forced = allocate([1, 9], 100, lower=[0.1, 0.3], upper=[0.5, 0.8])
    assert forced.status == AllocationStatus.FORCED_UNIFORM
    assert forced.shots.tolist() == [50, 50]
    inactive = allocate([1, 9], 100, lower=[0, 0], upper=[0, 0])
    assert inactive.status == AllocationStatus.GUARDED
    assert inactive.shots.tolist() == [25, 75]
    optimum = allocate([1, 1], 100, lower=[0.1, 0.7], upper=[0.1, 0.7])
    assert optimum.status == AllocationStatus.OPTIMUM_AT_REFERENCE
    undefined = allocate([1, 9], 100, direction_defined=False)
    assert undefined.status == AllocationStatus.UNDEFINED_DIRECTION
    requested = allocate([1, 9], 100, mode="uniform")
    assert requested.status == AllocationStatus.UNIFORM_REFERENCE
    rounding = allocate([2, 1], 5, lower=[0, 1], upper=[0, 1])
    assert rounding.status == AllocationStatus.ROUNDING_FALLBACK
    assert rounding.reason == "no_verified_integer_improvement"


def test_positive_overlap_shortcut_requires_equal_reference():
    result = allocate([2, 1], 5, lower=[0.1, 0.1], upper=[0.8, 0.8])
    assert result.status != AllocationStatus.FORCED_UNIFORM
    assert result.worst_change <= result.guard_tolerance


def test_square_root_minimum_caps_and_zeros():
    ordinary = allocate([4, 16, 1], 120, mode="sqrt")
    assert ordinary.status == AllocationStatus.UNGUARDED
    assert ordinary.shots.tolist() == [34, 69, 17]
    bounded = allocate([0, 9, 0], 10, maximum=[3, 3, 8], mode="sqrt")
    assert bounded.shots.tolist() == [3, 3, 4]
    zero = allocate([0, 0, 0], 9, lower=[0, 1, 2], upper=[0, 1, 2])
    assert zero.status == AllocationStatus.OPTIMUM_AT_REFERENCE and zero.trace == 0
    custom = allocate([0, 0], 10, lower=[1, 2], upper=[1, 2], reference=[2, 8])
    assert custom.shots.tolist() == [2, 8] and custom.trace == 0


def test_uniform_rotation_tight_and_odd_budgets():
    assert uniform_reference(1392, 48).tolist() == [29] * 48
    for r in range(3):
        counts = uniform_reference(1904, 48, round_index=r)
        assert sum(counts) == 1904
        assert list(counts).count(40) == 32 and list(counts).count(39) == 16
    assert np.all(np.sum([uniform_reference(1904, 48, round_index=r) for r in range(3)], axis=0) == 119)
    assert uniform_reference(7, 3).tolist() == [3, 2, 2]
    assert uniform_reference(10, 2, maximum=[3, 8]).tolist() == [3, 7]
    tight = allocate([1, 4, 9], 6, lower=[0, 0, 1], upper=[0, 0, 1])
    assert tight.shots.tolist() == [2, 2, 2]


@pytest.mark.parametrize("changes", [
    {"v": [-1, 1]}, {"v": [np.nan, 1]}, {"v": [np.inf, 1]}, {"v": []},
    {"lower": [-1, 0]}, {"upper": [0, 0]}, {"lower": [1]}, {"upper": [np.inf, 1]},
    {"total": 4.5}, {"minimum": 0}, {"maximum": 3.5}, {"reference": [2.5, 3.5]},
])
def test_invalid_inputs(changes):
    arguments = dict(v=[1, 2], total=6, lower=[0.1, 0.3], upper=[0.5, 0.8])
    arguments.update(changes)
    with pytest.raises(ValueError):
        allocate(**arguments)


@pytest.mark.parametrize("options", [
    dict(total=3), dict(total=10, maximum=4), dict(total=6, maximum=[1, 8]),
    dict(total=6, reference=[2, 2]), dict(total=6, reference=[1, 5]),
])
def test_infeasible_inputs_are_identified(options):
    with pytest.raises(InfeasibleInput) as error:
        allocate([1, 2], lower=[0, 0], upper=[0, 0], **options)
    assert error.value.status == "infeasible_input"


def test_solver_failure_is_safe(monkeypatch):
    def fail(*args, **kwargs):
        raise cp.error.SolverError("injected failure")
    monkeypatch.setattr(cp.Problem, "solve", fail)
    result = allocate([4, 16, 1], 120, lower=[0, 0, 1], upper=[0, 0, 1])
    assert result.status == AllocationStatus.NUMERICAL_FALLBACK
    assert result.shots.tolist() == [40, 40, 40]
    assert result.worst_change == 0 and result.solver_status == "error"
    assert "injected failure" in result.reason


def test_solver_infeasible_status_is_logged(monkeypatch):
    def fail(self, **kwargs):
        self._status = cp.INFEASIBLE
    monkeypatch.setattr(cp.Problem, "solve", fail)
    result = allocate([4, 16, 1], 120, lower=[0, 0, 1], upper=[0, 0, 1])
    assert result.status == AllocationStatus.NUMERICAL_FALLBACK
    assert result.solver_status == "infeasible" and result.worst_change == 0


@pytest.mark.parametrize("scale", [1e-12, 1, 1e12])
def test_scale_aware_guard_and_trace(scale):
    result = allocate(np.array([4, 16, 1]) * scale, 120,
                      lower=np.array([0, 0, 1]) * scale, upper=np.array([0, 0, 1]) * scale)
    assert result.status == AllocationStatus.GUARDED
    assert result.worst_change <= result.guard_tolerance
    assert result.trace / scale == pytest.approx(0.47503494060097834, abs=1e-8)
    assert result.guard_tolerance / scale == pytest.approx(2.5e-12)


def test_endpoint_enumeration_and_sampled_coefficients():
    random = np.random.Generator(np.random.PCG64(504))
    passed = 0
    for _ in range(100):
        lower = random.uniform(0, 1, 4)
        upper = lower + random.uniform(0, 1, 4)
        candidate = uniform_reference(30, 4, round_index=int(random.integers(10)))
        # A random composition need not pass. Check every passing one at the same w.
        candidate = random.multinomial(22, [0.25] * 4) + 2
        reference = uniform_reference(30, 4)
        d = 1 / candidate - 1 / reference
        endpoints = [np.dot(w, d) for w in product(*zip(lower, upper))]
        value = robust_change(candidate, reference, lower, upper)
        assert value == pytest.approx(max(endpoints), abs=1e-14)
        if value <= guard_tolerance(reference, upper):
            passed += 1
            for _ in range(20):
                w = random.uniform(lower, upper)
                assert np.sum(w / candidate) - np.sum(w / reference) <= guard_tolerance(reference, upper) + 1e-14
    assert passed > 0


def test_seeded_allocation_properties():
    random = np.random.Generator(np.random.PCG64(505))
    for _ in range(24):
        cells = int(random.integers(2, 6))
        total = int(random.integers(2 * cells, 8 * cells))
        v = random.uniform(0, 5, cells)
        v[random.random(cells) < 0.2] = 0
        lower = random.uniform(0, 0.8, cells)
        upper = lower + random.uniform(0, 0.5, cells)
        result = allocate(v, total, lower=lower, upper=upper, maximum=total)
        assert sum(result.shots) == total and np.all(result.shots >= 2)
        assert np.all(result.shots <= total)
        assert result.worst_change <= result.guard_tolerance
        assert result.trace <= result.reference_trace * (1 + 1e-10)
        assert result.lower_bound <= result.trace + 1e-8
        assert not result.shots.flags.writeable

