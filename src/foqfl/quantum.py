"""Four-qubit CPU simulator. Exact quantities are offline diagnostics."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Iterator

import numpy as np
from numpy.typing import ArrayLike
import pennylane as qml

from .sampling import ShotContext, ShotEstimate, ShotLedger, _draw_pauli, probabilities


N_QUBITS = 4
N_ANGLES = 8
READOUT = 3
RING = ((0, 1), (1, 2), (2, 3), (3, 0))


def ansatz(x: ArrayLike, theta: ArrayLike, *, depolarizing: float = 0.) -> None:
    """Queue RY encoding, then two RY/CNOT-ring layers. Angles are unshared."""
    for wire in range(N_QUBITS):
        qml.RY(x[..., wire], wires=wire)
        if depolarizing:
            qml.DepolarizingChannel(depolarizing, wires=wire)
    for layer in range(2):
        for wire in range(N_QUBITS):
            qml.RY(theta[..., layer * N_QUBITS + wire], wires=wire)
            if depolarizing:
                qml.DepolarizingChannel(depolarizing, wires=wire)
        for edge in RING:
            qml.CNOT(wires=edge)
            if depolarizing:
                for wire in edge:
                    qml.DepolarizingChannel(depolarizing, wires=wire)


@dataclass(frozen=True)
class ReadoutNoise:
    """Independent symmetric classical outcome flips with probability flip."""

    flip: float = 0.0

    def __post_init__(self):
        if type(self.flip) not in (int, float) or not np.isfinite(self.flip) or not 0 <= self.flip <= 1:
            raise ValueError("readout flip probability must be finite and in [0, 1]")


@dataclass(frozen=True)
class SimulationStats:
    diagnostic_settings: int = 0
    sampling_settings: int = 0
    cache_hits: int = 0
    simulated_settings: int = 0
    device_batches: int = 0
    diagnostic_simulation_seconds: float = 0.0
    sampling_simulation_seconds: float = 0.0
    measurement_calls: int = 0
    measurement_shots: int = 0


def _batch(x, theta):
    x, theta = np.asarray(x, dtype=float), np.asarray(theta, dtype=float)
    for name, value, width in (("x", x, N_QUBITS), ("theta", theta, N_ANGLES)):
        if value.ndim not in (1, 2) or value.shape[-1] != width or not np.isfinite(value).all():
            raise ValueError(f"{name} must be finite with shape ({width},) or (n, {width})")
        if value.ndim == 2 and not len(value):
            raise ValueError(f"{name} batch cannot be empty")
    scalar = x.ndim == theta.ndim == 1
    try:
        batch_shape = np.broadcast_shapes(x.shape[:-1], theta.shape[:-1])
    except ValueError as exc:
        raise ValueError("x and theta batch lengths must match or one must be 1") from exc
    return (
        np.atleast_2d(np.broadcast_to(x, batch_shape + (N_QUBITS,))).copy(),
        np.atleast_2d(np.broadcast_to(theta, batch_shape + (N_ANGLES,))).copy(),
        scalar,
    )


def _result(values, scalar):
    return float(values[0]) if scalar else values


def _labels(y, n):
    values = np.asarray(y)
    if values.dtype.kind not in "iuf" or not np.isin(values, [-1, 1]).all():
        raise ValueError("labels must be +1 malignant or -1 benign")
    if values.ndim == 0:
        return np.full(n, values.item(), dtype=float)
    if values.shape != (n,):
        raise ValueError("labels must be scalar or match the batch length")
    return values.astype(float)


def squared_loss(f: ArrayLike, y: ArrayLike) -> float | np.ndarray:
    """Return (f-y)^2/2 on the expectation scale."""
    values = np.asarray(f, dtype=float)
    if values.ndim > 1 or not np.isfinite(values).all() or np.any(np.abs(values) > 1):
        raise ValueError("f must be finite and in [-1, 1]")
    labels = _labels(y, values.size)
    return _result((np.atleast_1d(values) - labels) ** 2 / 2, values.ndim == 0)


class _ProbabilityEngine:
    def __init__(self, depolarizing: float | None = None, readout: int = READOUT):
        if depolarizing is not None and (type(depolarizing) not in (int, float)
                                         or not 0 <= depolarizing <= 1):
            raise ValueError("depolarizing probability must be finite and in [0, 1]")
        if type(readout) is not int or not 0 <= readout < N_QUBITS:
            raise ValueError("readout must be a circuit wire")
        device = qml.device("default.qubit" if depolarizing is None else "default.mixed", wires=N_QUBITS)

        @qml.qnode(device, interface=None, diff_method=None, cache=False, shots=None)
        def probabilities(x, theta):
            ansatz(x, theta, depolarizing=depolarizing or 0.)
            return qml.probs(wires=readout)

        self._qnode = probabilities
        self._cache = {}
        self._closed = False
        self.stats = SimulationStats()

    def close(self):
        self._closed = True
        self._cache.clear()

    def evaluate(self, x, theta, noise, *, diagnostic):
        if self._closed:
            raise RuntimeError("simulation scope is closed")
        if not isinstance(noise, ReadoutNoise):
            raise ValueError("noise must be ReadoutNoise")
        field = "diagnostic_settings" if diagnostic else "sampling_settings"
        self.stats = replace(self.stats, **{field: getattr(self.stats, field) + len(x)})
        keys = [(a.tobytes(), b.tobytes(), float(noise.flip)) for a, b in zip(x, theta)]
        missing = {key: i for i, key in enumerate(keys) if key not in self._cache}
        self.stats = replace(self.stats, cache_hits=self.stats.cache_hits + len(keys) - len(missing))
        if missing:
            positions = list(missing.values())
            start = perf_counter()
            ideal = np.asarray(self._qnode(x[positions], theta[positions]))[:, 0]
            elapsed = perf_counter() - start
            noisy = probabilities(noise.flip + (1 - 2 * noise.flip) * probabilities(ideal))
            self._cache.update(zip(missing, noisy.tolist()))
            field = "diagnostic_simulation_seconds" if diagnostic else "sampling_simulation_seconds"
            self.stats = replace(
                self.stats, simulated_settings=self.stats.simulated_settings + len(missing),
                device_batches=self.stats.device_batches + 1,
                **{field: getattr(self.stats, field) + elapsed},
            )
        return np.array([self._cache[key] for key in keys])


class ExactCircuit:
    """Offline diagnostics. Pass only SampledCircuit to future scheduling code."""

    def __init__(self, engine: _ProbabilityEngine):
        self._engine = engine

    def f(self, x: ArrayLike, theta: ArrayLike, *,
          noise: ReadoutNoise = ReadoutNoise()) -> float | np.ndarray:
        x, theta, scalar = _batch(x, theta)
        return _result(2 * self._engine.evaluate(x, theta, noise, diagnostic=True) - 1, scalar)

    def shifted(self, x: ArrayLike, theta: ArrayLike, *,
                noise: ReadoutNoise = ReadoutNoise()) -> np.ndarray:
        """Expectations with shape (8,2) or (n,8,2), sign axis ordered plus, minus."""
        x, theta, scalar = _batch(x, theta)
        shifted = np.broadcast_to(theta[:, None, None, :], (len(theta), 8, 2, 8)).copy()
        for angle in range(N_ANGLES):
            shifted[:, angle, 0, angle] += np.pi / 2
            shifted[:, angle, 1, angle] -= np.pi / 2
        repeated_x = np.broadcast_to(x[:, None, None, :], (len(x), 8, 2, 4))
        f = 2 * self._engine.evaluate(
            repeated_x.reshape(-1, 4), shifted.reshape(-1, 8), noise, diagnostic=True
        ) - 1
        f = f.reshape(-1, 8, 2)
        return f[0] if scalar else f

    def gradient(self, x: ArrayLike, theta: ArrayLike, *,
                 noise: ReadoutNoise = ReadoutNoise()) -> np.ndarray:
        shifted = self.shifted(x, theta, noise=noise)
        return (shifted[..., 0] - shifted[..., 1]) / 2

    def loss_gradient(self, x: ArrayLike, theta: ArrayLike, y: ArrayLike, *,
                      noise: ReadoutNoise = ReadoutNoise()) -> np.ndarray:
        x, theta, scalar = _batch(x, theta)
        labels = _labels(y, len(x))
        f = np.asarray(self.f(x, theta, noise=noise))
        result = (f - labels)[:, None] * self.gradient(x, theta, noise=noise)
        return result[0] if scalar else result


class SampledCircuit:
    """Draw independent outcomes at caller-supplied counts. No allocation policy."""

    def __init__(self, engine: _ProbabilityEngine):
        self._engine = engine
        self.ledger = ShotLedger()

    def measure(self, x: ArrayLike, theta: ArrayLike, shots: ArrayLike,
                random: np.random.Generator, *,
                noise: ReadoutNoise = ReadoutNoise(),
                contexts: tuple[ShotContext, ...] | None = None) -> ShotEstimate:
        x, theta, scalar = _batch(x, theta)
        counts = np.asarray(shots)
        if counts.dtype.kind not in "iu" or np.any(counts < 1):
            raise ValueError("shots must be positive integers")
        if counts.ndim > 1 or (counts.ndim == 1 and counts.shape != (len(x),)):
            raise ValueError("shots must be scalar or match the batch length")
        if not isinstance(random, np.random.Generator):
            raise ValueError("random must be a NumPy Generator")
        counts = np.broadcast_to(counts, (len(x),))
        probability = self._engine.evaluate(x, theta, noise, diagnostic=False)
        # No measured outcomes are cached. Each entry and each call gets a fresh draw.
        result = _draw_pauli(probability, counts, random, self.ledger, contexts)
        self._engine.stats = replace(
            self._engine.stats,
            measurement_calls=self._engine.stats.measurement_calls + 1,
            measurement_shots=self._engine.stats.measurement_shots + sum(map(int, counts)),
        )
        if scalar:
            return ShotEstimate(int(result.plus_counts[0]), int(counts[0]))
        return result


@dataclass(frozen=True)
class SimulationScope:
    exact: ExactCircuit
    sampled: SampledCircuit
    _engine: _ProbabilityEngine

    def new_sampler(self) -> SampledCircuit:
        """Share scoped circuit probabilities and give the caller its own shot ledger."""
        return SampledCircuit(self._engine)

    @property
    def stats(self) -> SimulationStats:
        return self._engine.stats


@contextmanager
def simulation_scope(*, depolarizing: float | None = None, readout: int = READOUT) -> Iterator[SimulationScope]:
    """Reuse probabilities only while settings are frozen within this scope."""
    engine = _ProbabilityEngine(depolarizing, readout)
    try:
        yield SimulationScope(ExactCircuit(engine), SampledCircuit(engine), engine)
    finally:
        engine.close()

