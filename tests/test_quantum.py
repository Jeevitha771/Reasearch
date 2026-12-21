"""Circuit checks use only synthetic settings and offline diagnostics."""

from itertools import product

import numpy as np
import pennylane as qml
import pytest

from foqfl.quantum import (
    READOUT, RING, ReadoutNoise, ansatz, simulation_scope, squared_loss,
)
from foqfl.quantum_checks import circuit_report, light_cone_norms
from foqfl.randomness import Stream, rng


@pytest.fixture
def settings():
    random = rng(22, Stream.INITIALIZATION, 2)
    return random.uniform(-np.pi, np.pi, (5, 4)), random.uniform(-np.pi, np.pi, (5, 8))


def test_basis_states():
    bits = np.array(list(product((0, 1), repeat=4)))
    target = bits.copy()
    for _ in range(2):
        for control, wire in RING:
            target[:, wire] ^= target[:, control]
    with simulation_scope() as scope:
        actual = scope.exact.f(bits * np.pi, np.zeros(8))
        assert np.allclose(actual, 1 - 2 * target[:, READOUT], atol=1e-12)
        assert scope.exact.f(np.zeros(4), np.zeros(8)) == pytest.approx(1)
        assert abs(scope.exact.f(np.zeros(4), np.full(8, np.pi))) == pytest.approx(1)


def test_gate_order_and_backward_cone(settings):
    _, theta = settings
    with qml.queuing.AnnotatedQueue() as queue:
        ansatz(np.zeros(4), theta[0])
    ops = qml.tape.QuantumScript.from_queue(queue).operations
    assert [op.name for op in ops] == ["RY"] * 8 + ["CNOT"] * 4 + ["RY"] * 4 + ["CNOT"] * 4
    assert [tuple(op.wires) for op in ops[8:12]] == list(RING)
    assert [float(op.parameters[0]) for op in ops[4:8] + ops[12:16]] == theta[0].tolist()
    observable = qml.matrix(qml.PauliZ(READOUT), wire_order=range(4))
    for edge in reversed(RING):
        u = qml.matrix(qml.CNOT(edge), wire_order=range(4))
        observable = u.conj().T @ observable @ u
    z = np.diag([1, -1])
    assert np.allclose(observable, np.kron(np.kron(np.kron(z, z), z), z))
    assert np.all(np.max([light_cone_norms(row) for row in theta], axis=0) > 1e-3)


def test_shapes_ranges_and_batching(settings):
    x, theta = settings
    with simulation_scope() as scope:
        f = scope.exact.f(x, theta)
        assert f.shape == (5,) and np.all(np.abs(f) <= 1)
        assert isinstance(scope.exact.f(x[0], theta[0]), float)
        assert scope.exact.f(x, theta[0]).shape == (5,)
        assert scope.exact.f(x[0], theta).shape == (5,)
        assert scope.exact.shifted(x, theta).shape == (5, 8, 2)
        assert scope.exact.shifted(x[0], theta[0]).shape == (8, 2)
        assert scope.exact.gradient(x, theta).shape == (5, 8)
        assert scope.exact.loss_gradient(x[0], theta[0], 1).shape == (8,)
        assert scope.exact.loss_gradient(x, theta, np.array([1, -1, 1, -1, 1])).shape == (5, 8)
        assert np.allclose(f, [scope.exact.f(a, b) for a, b in zip(x, theta)])


def test_individual_shifts_and_half_difference(settings):
    x, theta = (a[0] for a in settings)
    with simulation_scope() as scope:
        shifted = scope.exact.shifted(x, theta)
        assert scope.stats.simulated_settings == 16
        for angle in range(8):
            for sign, step in enumerate((np.pi / 2, -np.pi / 2)):
                moved = theta.copy()
                moved[angle] += step
                assert shifted[angle, sign] == pytest.approx(scope.exact.f(x, moved), abs=1e-12)
        assert np.allclose(scope.exact.gradient(x, theta), (shifted[:, 0] - shifted[:, 1]) / 2)
        assert scope.stats.simulated_settings == 16


def test_generic_sensitivity_and_finite_differences():
    report = circuit_report(seed=11, cases=12, repeats=1)
    assert report["status"] == "passed"
    assert report["absolute_tolerance"] == 1e-5
    for item in report["checks"]:
        assert min(item["per_angle_max_abs_derivative"]) > 1e-3
        assert item["max_f_gradient_error"] < 1e-5
        assert item["max_loss_gradient_error"] < 1e-5
    cold = report["benchmark"]["cold_stats"][0]
    warm = report["benchmark"]["after_warm_stats"][0]
    assert cold["simulated_settings"] == warm["simulated_settings"] == 34
    assert cold["device_batches"] == warm["device_batches"] == 2


def test_expectation_scale_labels_and_noise(settings):
    x, theta = (a[0] for a in settings)
    assert squared_loss(-1, 1) == 2
    assert squared_loss(1, -1) == 2
    assert squared_loss(1, 1) == 0
    with simulation_scope() as scope:
        ideal = scope.exact.f(x, theta)
        for p in (0.0, 0.17, 0.5, 1.0):
            noise = ReadoutNoise(p)
            assert scope.exact.f(x, theta, noise=noise) == pytest.approx((1 - 2 * p) * ideal)
            for y in (-1, 1):
                f = scope.exact.f(x, theta, noise=noise)
                assert np.allclose(scope.exact.loss_gradient(x, theta, y, noise=noise),
                                   (f - y) * scope.exact.gradient(x, theta, noise=noise))


def test_cache_settings_and_scope_lifetime(settings):
    x, theta = (a[0].copy() for a in settings)
    with simulation_scope() as scope:
        scope.exact.f(x, theta)
        scope.exact.f(x.copy(), theta.copy())
        assert scope.stats.simulated_settings == 1 and scope.stats.cache_hits == 1
        x[0] += 0.21
        scope.exact.f(x, theta)
        assert scope.stats.simulated_settings == 2
        theta[0] += 0.12
        scope.exact.f(x, theta)
        assert scope.stats.simulated_settings == 3
        scope.exact.f(x, theta, noise=ReadoutNoise(0.1))
        assert scope.stats.simulated_settings == 4
        scope.exact.f(x, theta, noise=ReadoutNoise(0.1))
        assert scope.stats.cache_hits == 2
        snapshot = scope.stats
        with simulation_scope() as other:
            other.exact.f(x, theta)
            assert other.stats.simulated_settings == 1
        assert scope.stats == snapshot
    with pytest.raises(RuntimeError, match="closed"):
        scope.exact.f(x, theta)


def test_sampled_boundary_and_fresh_outcomes(settings):
    x, theta = settings
    shots = np.array([20, 21, 22, 23, 24])
    random = rng(11, Stream.PRODUCTION, 0)
    replay = rng(11, Stream.PRODUCTION, 0)
    with simulation_scope() as scope:
        assert not hasattr(scope.sampled, "f") and not hasattr(scope.sampled, "gradient")
        probability = (scope.exact.f(x, theta) + 1) / 2
        first = scope.sampled.measure(x, theta, shots, random)
        second = scope.sampled.measure(x, theta, shots, random)
        assert np.array_equal(first.plus_counts, replay.binomial(shots, probability))
        assert np.array_equal(second.plus_counts, replay.binomial(shots, probability))
        assert np.array_equal(first.mean, 2 * first.plus_counts / shots - 1)
        assert scope.stats.simulated_settings == 5 and scope.stats.cache_hits == 10
        assert scope.stats.measurement_shots == 2 * sum(shots)
        assert scope.stats.measurement_calls == 2
        assert scope.stats.diagnostic_settings == 5 and scope.stats.sampling_settings == 10
        # Sampling exact probabilities is an implementation detail. Returns contain counts only.
        assert set(vars(first)) == {"plus_counts", "shots"}
        sample = scope.sampled.measure(x[0], theta[0], 100, random)
        assert isinstance(sample.plus_counts, int) and -1 <= sample.mean <= 1
    with pytest.raises(RuntimeError, match="closed"):
        scope.sampled.measure(x[0], theta[0], 100, random)


def test_sampling_independence_for_repeated_settings(settings):
    x, theta = (a[0] for a in settings)
    random = rng(22, Stream.PRODUCTION, 9)
    with simulation_scope() as scope:
        # All 10,000 entries use one cached probability, with independent binomial draws.
        values = scope.sampled.measure(np.tile(x, (10000, 1)), theta, 10, random)
        f = scope.exact.f(x, theta)
        assert abs(np.mean(values.mean) - f) < 0.02
        assert np.var(values.mean) == pytest.approx((1 - f**2) / 10, abs=0.003)
        assert scope.stats.simulated_settings == 1


@pytest.mark.parametrize("x,theta", [
    (np.zeros(3), np.zeros(8)), (np.zeros(4), np.zeros(9)),
    (np.full(4, np.nan), np.zeros(8)), (np.zeros(4), np.full(8, np.inf)),
    (np.zeros((2, 4)), np.zeros((3, 8))), (np.zeros((0, 4)), np.zeros(8)),
])
def test_invalid_shapes(x, theta):
    with simulation_scope() as scope, pytest.raises(ValueError):
        scope.exact.f(x, theta)


@pytest.mark.parametrize("shots", [0, -1, 2.5, True, [2, 3], [[2]]])
def test_invalid_shots(shots):
    with simulation_scope() as scope, pytest.raises(ValueError, match="shots"):
        scope.sampled.measure(np.zeros(4), np.zeros(8), shots, rng(11, Stream.PRODUCTION))


@pytest.mark.parametrize("label", [0, 2, True, [1, -1], np.nan])
def test_invalid_labels(label):
    with simulation_scope() as scope, pytest.raises(ValueError, match="labels"):
        scope.exact.loss_gradient(np.zeros(4), np.zeros(8), label)


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_noise(p):
    with pytest.raises(ValueError, match="probability"):
        ReadoutNoise(p)

