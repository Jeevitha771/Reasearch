from itertools import product
from pathlib import Path

import numpy as np
import pytest

from foqfl.config import load_config, Method
from foqfl.gradients import (
    SharedResidual, ShiftSamples, coefficients, conditional_covariance, estimate_gradient,
    full_covariance, sample_forward, sample_shifts,
)
from foqfl.quantum import simulation_scope
from foqfl.sampling import ShotEstimate, Stage


def test_local_products_and_unequal_weights_once():
    forward = ShotEstimate([10, 5, 2, 8], [10] * 4)
    residual = SharedResidual(forward, [-1, 1, -1, 1])
    plus = np.broadcast_to(np.array([10, 0, 8, 4])[:, None], (4, 8))
    minus = np.broadcast_to(np.array([0, 5, 3, 6])[:, None], (4, 8))
    shifts = ShiftSamples(ShotEstimate(np.stack([plus, minus], axis=-1), 10), Stage.PRODUCTION)
    result = estimate_gradient(residual, shifts, [0, 0, 1, 1], [0.3, 0.7])
    # Residuals [2,-1,0.4,-0.4], derivatives [1,-0.5,0.5,-0.2].
    assert np.allclose(result.local[0], 1.25)
    assert np.allclose(result.local[1], 0.14)
    assert np.allclose(result.global_gradient, 0.3 * 1.25 + 0.7 * 0.14)
    assert not residual.values.flags.writeable
    assert residual.values is residual.values  # One stored value, no resampling property.
    with pytest.raises(ValueError, match="fresh production"):
        estimate_gradient(residual, ShiftSamples(shifts.measurements, Stage.PILOT),
                          [0, 0, 1, 1], [0.3, 0.7])


def test_full_covariance_by_enumerating_independent_bernoulli_outcomes():
    f, y = np.array([0.2]), np.array([-1])
    shifted = np.ones((1, 8, 2))
    shifted[0, :2] = [[0.4, -0.2], [-0.6, 0.8]]
    # One forward and four nontrivial shifted draws, one shot each, exactly 32 states.
    probabilities = (1 + np.r_[f, shifted[0, :2].ravel()]) / 2
    values, masses = [], []
    for bits in product((0, 1), repeat=5):
        mass = np.prod([p if b else 1 - p for p, b in zip(probabilities, bits)])
        outcomes = 2 * np.array(bits) - 1
        gradient = np.zeros(8)
        gradient[:2] = (outcomes[0] - y[0]) * (outcomes[[1, 3]] - outcomes[[2, 4]]) / 2
        masses.append(mass)
        values.append(gradient)
    values, masses = np.array(values), np.array(masses)
    mean = np.einsum("r,rj->j", masses, values)
    centered = values - mean
    covariance = np.einsum("r,rj,rk->jk", masses, centered, centered)
    target = full_covariance(f, shifted, y, [1], np.ones((1, 8, 2), int), [0], [1.0])
    assert np.allclose(target.mean, mean, atol=1e-14)
    assert np.allclose(target.covariance, covariance, atol=1e-14)
    assert abs(target.covariance[0, 1]) > 0.1
    # Explicitly catch omission of the forward/production product contribution.
    g = (shifted[0, :, 0] - shifted[0, :, 1]) / 2
    d = np.sum(1 - shifted[0] ** 2, axis=-1) / 4
    incomplete = np.diag((f[0] - y[0])**2 * d) + (1 - f[0]**2) * np.outer(g, g)
    assert np.allclose(np.diag(target.covariance - incomplete), (1 - f[0]**2) * d)


def test_batch_two_scaling_and_conditional_production_only():
    f = np.array([0.3, -0.2])
    shifted = np.linspace(-0.8, 0.9, 32).reshape(2, 8, 2)
    labels = [1, -1]
    counts = np.arange(2, 34).reshape(2, 8, 2)
    one = full_covariance(f, shifted, labels, [7, 11], counts, [0, 1], [0.3, 0.7])
    two = full_covariance(np.repeat(f, 2), np.repeat(shifted, 2, axis=0),
                          np.repeat(labels, 2), [7, 7, 11, 11],
                          np.repeat(counts, 2, axis=0), [0, 0, 1, 1], [0.3, 0.7])
    assert np.allclose(two.mean, one.mean, atol=1e-15)
    assert np.allclose(two.covariance, one.covariance / 2, atol=1e-15)
    residual = SharedResidual(ShotEstimate([2, 4], [7, 11]), labels)
    fixed = conditional_covariance(residual, shifted, counts, [0, 1], [0.3, 0.7])
    assert np.count_nonzero(fixed.covariance - np.diag(np.diag(fixed.covariance))) == 0
    manual = np.zeros(8)
    for i in range(2):
        for j in range(8):
            for sign in range(2):
                manual[j] += ([0.3, 0.7][i] * residual.values[i] / 2) ** 2 * (
                    1 - shifted[i, j, sign] ** 2
                ) / counts[i, j, sign]
    assert np.allclose(np.diag(fixed.covariance), manual, atol=1e-15)


@pytest.mark.parametrize("client,weights", [
    ([0, -1], [0.3, 0.7]), ([0, 2], [0.3, 0.7]), ([0, 0], [0.3, 0.7]),
    ([0, 1], [0.3, 0.6]), ([0, 1], [0, 1]), ([0.0, 1.0], [0.3, 0.7]),
])
def test_invalid_client_weights(client, weights):
    with pytest.raises(ValueError):
        coefficients(client, weights)


def test_shared_forward_streams_and_full_pilot_budget():
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "pilot.yaml")
    x, theta = np.linspace(-1, 1, 12).reshape(3, 4), np.linspace(-0.8, 1.1, 8)
    with simulation_scope() as scope:
        residual = sample_forward(scope.sampled, x, theta, [1, -1, 1], config.forward_shots,
                                  [0, 1, 2], 11, method="guarded_box")
        fixed = residual.values
        sample_forward(scope.sampled, x[:2], theta, [1, 1], config.proxy_forward_shots,
                       [0, 0], 11, method="guarded_box", stage=Stage.VALIDATION_FORWARD)
        sample_shifts(scope.sampled, x[:2], theta, config.proxy_shots_per_sign, [0, 0], 11,
                      method="guarded_box", stage=Stage.VALIDATION_SHIFT)
        pilots = sample_shifts(scope.sampled, x, theta, config.pilot_shots_per_sign, [0, 1, 2], 11,
                               method="guarded_box", stage=Stage.PILOT)
        scope.sampled.ledger.discard(scope.sampled.ledger.entries[-1].request, "pilot not used as production")
        counts = np.array(config.budget(Method.GUARDED).reference(0)).reshape(3, 8, 2)
        production = sample_shifts(scope.sampled, x, theta, counts, [0, 1, 2], 11, method="guarded_box")
        result = estimate_gradient(residual, production, [0, 1, 2], [0.2, 0.3, 0.5])
        assert residual.values is fixed
        summary = scope.sampled.ledger.summary()
        assert summary["total_shots"] == scope.stats.measurement_shots == 2000
        assert summary["discarded_shots"] == 384
        assert summary["stage_shots"] == {
            "train_forward": 96, "validation_forward": 32, "validation_shift": 96,
            "pilot": 384, "production": 1392,
        }
        assert np.all(np.isfinite(result.global_gradient))
        assert pilots.measurements.shots.min() == 8
        assert production.measurements.shots.min() == 29
        saved = production.measurements.plus_counts.copy()
    with simulation_scope() as other:
        repeated = sample_forward(other.sampled, x, theta, [1, -1, 1], 32,
                                  [0, 1, 2], 11, method="paired")
        # Skipping all pilot and validation work leaves forward/production draws unchanged.
        production = sample_shifts(other.sampled, x, theta, counts, [0, 1, 2], 11, method="paired")
        assert np.array_equal(repeated.values, fixed)
        assert np.array_equal(production.measurements.plus_counts, saved)

