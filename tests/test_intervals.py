import numpy as np
import pytest
from scipy.stats import binomtest

from foqfl.intervals import (
    Interval, IntervalMethod, empirical_bernstein_radius, pauli_variance_interval, probability_interval,
)
from foqfl.protection_checks import enumeration_report


@pytest.mark.parametrize("m", [1, 8, 100])
def test_clopper_pearson_boundary_formulas(m):
    delta = 0.05
    zero, full = probability_interval(0, m, delta), probability_interval(m, m, delta)
    assert zero.lower == 0 and full.upper == 1
    assert zero.upper == pytest.approx(1 - (delta / 2)**(1 / m), abs=1e-12)
    assert full.lower == pytest.approx((delta / 2)**(1 / m), abs=1e-12)


def test_balanced_and_95_of_100():
    balanced = probability_interval(50, 100, 0.05)
    assert balanced.lower == pytest.approx(1 - balanced.upper, abs=1e-12)
    assert balanced.lower < 0.5 < balanced.upper
    exact = probability_interval(95, 100, 0.05)
    independent = binomtest(95, 100).proportion_ci(confidence_level=0.95, method="exact")
    assert exact.lower == pytest.approx(independent.low, abs=1e-11)
    assert exact.upper == pytest.approx(independent.high, abs=1e-11)
    assert empirical_bernstein_radius(95, 100, 0.05) == pytest.approx(0.336252, abs=1e-6)
    eb = probability_interval(95, 100, 0.05, method=IntervalMethod.EMPIRICAL_BERNSTEIN)
    variance = pauli_variance_interval(eb)
    assert variance.lower == 0
    assert variance.upper == pytest.approx(0.682188, abs=1e-6)


@pytest.mark.parametrize("lo,hi,expected", [
    (0.1, 0.6, (0.36, 1)), (0, 1, (0, 1)), (0.5, 0.5, (1, 1)),
    (0.01, 0.1, (0.0396, 0.36)), (0.9, 0.99, (0.0396, 0.36)),
])
def test_variance_mapping_including_maximum(lo, hi, expected):
    variance = pauli_variance_interval(Interval(lo, hi))
    assert (float(variance.lower), float(variance.upper)) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_eb_tiny_sample_clipping(k):
    interval = probability_interval(k, 2, 0.05 / 48, method=IntervalMethod.EMPIRICAL_BERNSTEIN)
    variance = pauli_variance_interval(interval)
    assert interval.lower == variance.lower == 0
    assert interval.upper == variance.upper == 1


@pytest.mark.parametrize("m", [0, -1, 2.5, True])
@pytest.mark.parametrize("method", list(IntervalMethod))
def test_invalid_m(m, method):
    with pytest.raises(ValueError):
        probability_interval(0, m, 0.05, method=method)


@pytest.mark.parametrize("delta", [0, 1, -0.1, 1.1, np.nan, np.inf, True])
@pytest.mark.parametrize("method", list(IntervalMethod))
def test_invalid_delta(delta, method):
    with pytest.raises(ValueError, match="delta"):
        probability_interval(0, 8, delta, method=method)


def test_eb_needs_two_and_counts_are_validated():
    with pytest.raises(ValueError, match="m >= 2"):
        probability_interval(0, 1, 0.05, method=IntervalMethod.EMPIRICAL_BERNSTEIN)
    with pytest.raises(ValueError, match="positive counts"):
        probability_interval(9, 8, 0.05)


def test_exact_enumerated_coverage_on_predeclared_grid():
    records = enumeration_report()
    assert len(records) == 26
    assert all(row["passed"] for row in records)
    for row in records:
        assert row["minimum_probability_coverage"] >= 1 - row["cell_delta"] - 1e-12
        assert row["minimum_variance_coverage"] >= 1 - row["cell_delta"] - 1e-12

