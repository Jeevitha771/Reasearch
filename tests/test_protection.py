import numpy as np
import pytest

from foqfl.data import LabeledRows, PreparedData
from foqfl.gradients import SharedResidual, ShiftSamples, sample_shifts
from foqfl.intervals import IntervalMethod, probability_interval, pauli_variance_interval
from foqfl.protection import (
    Cell, direction_from_samples, normalize_direction, sample_protected_direction, summarize_pilots,
)
from foqfl.quantum import simulation_scope
from foqfl.sampling import ShotEstimate, Stage


def _validation_only_data():
    # Nonfinite training/benign features make accidental access fail immediately.
    train = LabeledRows(np.array([0]), np.full((1, 4), np.nan), np.array([-1]))
    validation = LabeledRows(np.array([10, 11, 12]), np.array([[0.] * 4, [0.] * 4, [np.nan] * 4]),
                             np.array([1, 1, -1]))
    return PreparedData(train, validation, np.array([20]), None)


def test_normalization_known_unit_and_near_zero():
    known = normalize_direction([0, 0.3, -0.4, 0, 0, 0, 0, 0])
    assert known.norm == pytest.approx(0.5)
    assert np.allclose(known.unit, [0, 0.6, -0.8, 0, 0, 0, 0, 0])
    assert not known.unit.flags.writeable
    for gradient in (np.zeros(8), np.full(8, 1e-12), np.array([1e-10] + [0.] * 7)):
        direction = normalize_direction(gradient)
        assert not direction.defined and direction.unit is None
        assert direction.fallback_reason == "validation_gradient_near_zero"


def test_validation_gradient_products_average_and_cost():
    residual = SharedResidual(ShotEstimate([4, 12], [16, 16]), [1, 1])
    positive = np.broadcast_to(np.array([3, 0])[:, None], (2, 8))
    negative = np.broadcast_to(np.array([0, 2])[:, None], (2, 8))
    shifts = ShiftSamples(ShotEstimate(np.stack([positive, negative], axis=-1), 3), Stage.VALIDATION_SHIFT)
    direction = direction_from_samples(residual, shifts)
    # Residuals -1.5,-0.5 multiply derivatives 1,-2/3 before averaging.
    expected = (-1.5 + 1 / 3) / 2
    assert np.allclose(direction.mean_gradient, expected)
    assert np.allclose(direction.unit, np.full(8, -1 / np.sqrt(8)))
    assert direction.measured_shots == 128
    with pytest.raises(ValueError, match="malignant validation"):
        direction_from_samples(residual, ShiftSamples(shifts.measurements, Stage.PRODUCTION))


def test_zero_gradient_still_charges_all_validation_work():
    with simulation_scope() as scope:
        direction = sample_protected_direction(
            scope.sampled, _validation_only_data(), np.zeros(8), 11, method="test"
        )
        assert not direction.defined
        assert direction.measured_shots == scope.sampled.ledger.total_shots == 128
        assert scope.sampled.ledger.summary()["stage_shots"] == {
            "validation_forward": 32, "validation_shift": 96,
        }
        assert scope.stats.diagnostic_settings == 0
        assert all(str(record.context.client).startswith("proxy-")
                   for record in scope.sampled.ledger.entries)


def test_independent_direction_and_production_streams():
    x, theta = np.linspace(-1, 1, 12).reshape(3, 4), np.linspace(-0.7, 0.9, 8)
    with simulation_scope() as scope:
        sample_protected_direction(scope.sampled, _validation_only_data(), theta, 22, method="test")
        # Changing the validation round uses more independent validation work.
        sample_protected_direction(scope.sampled, _validation_only_data(), theta, 22,
                                   method="test", round_index=2)
        production = sample_shifts(scope.sampled, x, theta, 29, [0, 1, 2], 22, method="test")
        assert scope.sampled.ledger.total_shots == 256 + 1392
    with simulation_scope() as scope:
        replay = sample_shifts(scope.sampled, x, theta, 29, [0, 1, 2], 22, method="paired")
        assert np.array_equal(production.measurements.plus_counts, replay.measurements.plus_counts)


def _pilots(residual_means=None):
    if residual_means is None:
        forward = ShotEstimate([8, 4, 12], 16)
    else:
        forward = ShotEstimate(residual_means, 16)
    residual = SharedResidual(forward, [1, -1, 1])
    counts = (np.arange(48) % 9).reshape(3, 8, 2)
    return residual, ShiftSamples(ShotEstimate(counts, 8), Stage.PILOT)


@pytest.mark.parametrize("method", list(IntervalMethod))
def test_cell_order_family_correction_and_coefficient_scaling(method):
    residual, pilots = _pilots()
    direction = normalize_direction([0.3, 0.4, 0, 0, 0, 0, 0, 0])
    # Deliberately interleaved clients, unequal weights, batch size two at client 1.
    summary = summarize_pilots(residual, pilots, [1, 0, 1], [0.25, 0.75], direction, method=method)
    assert summary.family_size == 48
    assert summary.cell_delta == 0.05 / 48
    assert summary.cells[:2] == (Cell(0, 0, 0, 1), Cell(0, 0, 0, -1))
    assert summary.cells[16] == Cell(1, 0, 0, 1)
    assert summary.cells[32] == Cell(1, 1, 0, 1)
    c = [0.75 / 2, 0.25, 0.75 / 2]
    original = [1, 0, 2]
    for position, row in enumerate(original):
        for angle in range(8):
            for sign in range(2):
                h = position * 16 + angle * 2 + sign
                k, m = pilots.measurements.plus_counts[row, angle, sign], 8
                K = (c[row] * residual.values[row] / 2)**2
                q, v = k / m, 4 * (k / m) * (1 - k / m)
                probability = probability_interval(k, m, 0.05 / 48, method=method)
                variance = pauli_variance_interval(probability)
                assert summary.pilot_probability[h] == q
                assert summary.pilot_mean[h] == 2 * q - 1
                assert summary.pauli_variance_point[h] == v
                assert summary.gradient_scale_squared[h] == K
                assert summary.trace_point[h] == K * v
                assert summary.protected_point[h] == direction.unit[angle]**2 * K * v
                assert summary.L[h] == direction.unit[angle]**2 * K * variance.lower
                assert summary.U[h] == direction.unit[angle]**2 * K * variance.upper
    assert not summary.trace_point.flags.writeable
    exposed = summary.to_dict()
    assert "features" not in exposed and "outcomes" not in exposed
    assert not hasattr(summary, "exact") and not hasattr(summary, "sampled")


def test_zero_scaling_and_undefined_direction_fallback():
    residual, pilots = _pilots([16, 0, 16])
    known = normalize_direction([1, 0, 0, 0, 0, 0, 0, 0])
    summary = summarize_pilots(residual, pilots, [0, 1, 2], [0.2, 0.3, 0.5], known)
    assert np.all(summary.gradient_scale_squared == 0)
    assert np.all(summary.trace_point == 0)
    assert np.all(summary.protected_point == summary.L)
    assert np.all(summary.L == summary.U) and np.all(summary.U == 0)
    missing = summarize_pilots(residual, pilots, [0, 1, 2], [0.2, 0.3, 0.5],
                               normalize_direction(np.zeros(8)))
    assert missing.fallback_to_reference and not missing.direction_defined
    assert missing.protected_point is missing.L is missing.U is None


@pytest.mark.parametrize("threshold", [0, -1, np.nan, np.inf, True])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        normalize_direction(np.zeros(8), threshold=threshold)


def test_production_counts_cannot_be_used_as_pilots():
    residual, pilots = _pilots()
    with pytest.raises(ValueError, match="pilot-stage"):
        summarize_pilots(residual, ShiftSamples(pilots.measurements, Stage.PRODUCTION),
                         [0, 1, 2], [0.2, 0.3, 0.5], normalize_direction(np.ones(8)))

