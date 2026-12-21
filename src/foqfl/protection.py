"""Validation-only directions and count summaries for future scheduling."""

from dataclasses import asdict, dataclass, fields

import numpy as np
from numpy.typing import ArrayLike

from .data import PreparedData
from .gradients import SharedResidual, ShiftSamples, coefficients, sample_forward, sample_shifts
from .intervals import IntervalMethod, failure_probability, pauli_variance_interval, probability_interval
from .quantum import ReadoutNoise, SampledCircuit
from .sampling import Stage


def _freeze(value):
    result = np.array(value, copy=True)
    result.flags.writeable = False
    return result


def _threshold(value):
    if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
        raise ValueError("direction threshold must be positive and finite")
    return float(value)


@dataclass(frozen=True)
class DirectionEstimate:
    mean_gradient: np.ndarray
    norm: float
    unit: np.ndarray | None
    threshold: float
    measured_shots: int

    @property
    def defined(self):
        return self.unit is not None

    @property
    def fallback_reason(self):
        return None if self.defined else "validation_gradient_near_zero"


def normalize_direction(gradient: ArrayLike, *, threshold: float = 1e-10,
                        measured_shots: int = 0) -> DirectionEstimate:
    threshold = _threshold(threshold)
    gradient = np.asarray(gradient, dtype=float)
    if gradient.shape != (8,) or not np.isfinite(gradient).all():
        raise ValueError("direction gradient must be finite with shape (8,)")
    if type(measured_shots) is not int or measured_shots < 0:
        raise ValueError("measured_shots must be a nonnegative integer")
    norm = float(np.linalg.norm(gradient))
    if not np.isfinite(norm):
        raise ValueError("direction norm must be finite")
    unit = _freeze(gradient / norm) if norm > threshold else None
    return DirectionEstimate(_freeze(gradient), norm, unit, threshold, measured_shots)


def direction_from_samples(residual: SharedResidual, shifts: ShiftSamples, *,
                           threshold: float = 1e-10) -> DirectionEstimate:
    if shifts.stage != Stage.VALIDATION_SHIFT or not np.all(residual.labels == 1):
        raise ValueError("direction requires malignant validation measurements")
    means = np.asarray(shifts.measurements.mean)
    if residual.values.ndim != 1 or means.shape != (len(residual.values), 8, 2):
        raise ValueError("direction requires one validation batch")
    gradient = np.mean(residual.values[:, None] * (means[..., 0] - means[..., 1]) / 2, axis=0)
    cost = sum(map(int, np.asarray(residual.forward.shots).ravel()))
    cost += sum(map(int, np.asarray(shifts.measurements.shots).ravel()))
    return normalize_direction(gradient, threshold=threshold, measured_shots=cost)


def sample_protected_direction(sampled: SampledCircuit, data: PreparedData, theta: ArrayLike,
                               seed: int, *, method: str, round_index: int = 0,
                               examples: int = 2, forward_shots: int = 16, shift_shots: int = 3,
                               threshold: float = 1e-10,
                               noise: ReadoutNoise = ReadoutNoise(),
                               replicate: int | None = None) -> DirectionEstimate:
    _threshold(threshold)
    proxy = data.validation_subset(seed, examples, malignant_only=True, draw=round_index, replicate=replicate)
    # Every proxy input comes from the held-out validation pool. No training/test input is used.
    client = np.zeros(examples, dtype=int)
    residual = sample_forward(sampled, proxy.angles, theta, proxy.labels, forward_shots, client, seed,
                              method=method, round_index=round_index,
                              stage=Stage.VALIDATION_FORWARD, noise=noise, replicate=replicate)
    shifts = sample_shifts(sampled, proxy.angles, theta, shift_shots, client, seed,
                           method=method, round_index=round_index,
                           stage=Stage.VALIDATION_SHIFT, noise=noise, replicate=replicate)
    # Always measure all shifts, including when forward residuals are zero.
    return direction_from_samples(residual, shifts, threshold=threshold)


@dataclass(frozen=True)
class Cell:
    client: int
    example: int
    angle: int
    sign: int


@dataclass(frozen=True)
class PilotSummary:
    cells: tuple[Cell, ...]
    positive_counts: np.ndarray
    shots: np.ndarray
    pilot_probability: np.ndarray
    pilot_mean: np.ndarray
    pauli_variance_point: np.ndarray
    probability_lower: np.ndarray
    probability_upper: np.ndarray
    variance_lower: np.ndarray
    variance_upper: np.ndarray
    gradient_scale_squared: np.ndarray
    trace_point: np.ndarray
    protected_point: np.ndarray | None
    L: np.ndarray | None
    U: np.ndarray | None
    interval_method: IntervalMethod
    round_delta: float
    cell_delta: float
    direction_defined: bool

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, np.ndarray):
                object.__setattr__(self, field.name, _freeze(value))

    @property
    def family_size(self):
        return len(self.cells)

    @property
    def fallback_to_reference(self):
        return not self.direction_defined

    def to_dict(self):
        result = {field.name: getattr(self, field.name) for field in fields(self)}
        result["cells"] = [asdict(cell) for cell in self.cells]
        for name, value in result.items():
            if isinstance(value, np.ndarray):
                result[name] = value.tolist()
        result["family_size"] = self.family_size
        result["fallback_to_reference"] = self.fallback_to_reference
        return result


def summarize_pilots(residual: SharedResidual, pilots: ShiftSamples,
                     client: ArrayLike, weights: ArrayLike, direction: DirectionEstimate | None, *,
                     round_delta: float = 0.05,
                     method: IntervalMethod = IntervalMethod.CLOPPER_PEARSON) -> PilotSummary:
    """Count summaries only. Stable order is client, example, angle, then plus/minus."""
    round_delta = failure_probability(round_delta)
    method = IntervalMethod(method)
    c, client, _ = coefficients(client, weights)
    if pilots.stage != Stage.PILOT:
        raise ValueError("pilot summaries require pilot-stage counts")
    if residual.values.shape != (len(client),) or pilots.measurements.mean.shape != (len(client), 8, 2):
        raise ValueError("pilot summary requires one frozen training batch")
    order = np.argsort(client, kind="stable")
    ordered_client = client[order]
    cells, seen = [], {}
    for site in ordered_client:
        site = int(site)
        example = seen.get(site, 0)
        seen[site] = example + 1
        cells.extend(Cell(site, example, j, sign) for j in range(8) for sign in (1, -1))
    k = np.asarray(pilots.measurements.plus_counts)[order].ravel()
    m = np.asarray(pilots.measurements.shots)[order].ravel()
    cell_delta = failure_probability(round_delta / len(cells))
    probability = probability_interval(k, m, cell_delta, method=method)
    variance = pauli_variance_interval(probability)
    qhat = k / m
    fhat = 2 * qhat - 1
    variance_point = 1 - fhat**2
    k_scale = np.broadcast_to(((c * residual.values) / 2)[:, None, None],
                              (len(c), 8, 2))[order].ravel() ** 2
    trace = k_scale * variance_point
    protected, lower, upper = None, None, None
    direction_defined = direction is not None and direction.defined
    if direction_defined:
        a = np.asarray(direction.unit)
        if a.shape != (8,) or not np.isclose(np.linalg.norm(a), 1, rtol=0, atol=1e-12):
            raise ValueError("defined direction must be unit length")
        scale = k_scale * np.array([a[cell.angle] ** 2 for cell in cells])
        protected, lower, upper = scale * variance_point, scale * variance.lower, scale * variance.upper
    return PilotSummary(tuple(cells), k, m, qhat, fhat, variance_point, probability.lower,
                        probability.upper, variance.lower, variance.upper, k_scale, trace,
                        protected, lower, upper, method, round_delta, cell_delta, direction_defined)


def laplace_trace_point(summary: PilotSummary) -> np.ndarray:
    """Laplace-smoothed Pauli trace coefficients using q_hat = (k + 1) / (n + 2).

    Replaces the plug-in variance 4*q*(1-q) with its Beta(1,1)-smoothed counterpart
    so extreme pilot counts (k=0 or k=n) retain strictly positive variance estimates.
    Zero-residual cells still evaluate to 0 through summary.gradient_scale_squared.
    """
    k = np.asarray(summary.positive_counts, dtype=np.float64)
    n = np.asarray(summary.shots, dtype=np.float64)
    q_smooth = (k + 1.0) / (n + 2.0)
    variance_smooth = 4.0 * q_smooth * (1.0 - q_smooth)
    result = np.asarray(summary.gradient_scale_squared, dtype=np.float64) * variance_smooth
    result.flags.writeable = False
    return result

