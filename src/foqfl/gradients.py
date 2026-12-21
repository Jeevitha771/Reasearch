"""Shared forward residuals, staged shifts and fixed-input gradient statistics."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from .quantum import ReadoutNoise, SampledCircuit, _batch, _labels
from .randomness import Stream, rng
from .sampling import ShotContext, ShotEstimate, Stage, shot_counts


def _readonly(value, dtype=float):
    value = np.array(value, dtype=dtype, copy=True)
    value.flags.writeable = False
    return value


def coefficients(client: ArrayLike, weights: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    client, weights = np.asarray(client), np.asarray(weights, dtype=float)
    if client.ndim != 1 or not len(client) or client.dtype.kind not in "iu":
        raise ValueError("client must be a nonempty integer vector")
    if (weights.ndim != 1 or not len(weights) or not np.isfinite(weights).all()
            or np.any(weights <= 0) or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-12)):
        raise ValueError("weights must be positive and sum to one")
    if np.any(client < 0) or np.any(client >= len(weights)):
        raise ValueError("client index is outside weights")
    sizes = np.bincount(client.astype(int), minlength=len(weights))
    if not np.all(sizes > 0):
        raise ValueError("each client must contribute at least one example")
    return weights[client] / sizes[client], client, weights


@dataclass(frozen=True)
class SharedResidual:
    """One frozen forward realization, shared by scheduling and estimation."""

    forward: ShotEstimate
    labels: ArrayLike
    values: np.ndarray = field(init=False)

    def __post_init__(self):
        means = np.asarray(self.forward.mean)
        if means.ndim < 1:
            raise ValueError("forward needs a final example axis")
        labels = _labels(self.labels, means.shape[-1])
        object.__setattr__(self, "labels", _readonly(labels))
        object.__setattr__(self, "values", _readonly(means - labels))


@dataclass(frozen=True)
class ShiftSamples:
    measurements: ShotEstimate
    stage: Stage

    def __post_init__(self):
        if self.stage not in (Stage.PRODUCTION, Stage.PILOT, Stage.VALIDATION_SHIFT):
            raise ValueError("shift samples require a shift stage")
        shape = np.shape(self.measurements.mean)
        if len(shape) < 3 or shape[-2:] != (8, 2):
            raise ValueError("shift samples need example, eight-angle and two-sign axes")


@dataclass(frozen=True)
class GradientEstimate:
    local: np.ndarray
    global_gradient: np.ndarray


def estimate_gradient(residual: SharedResidual, shifts: ShiftSamples,
                      client: ArrayLike, weights: ArrayLike) -> GradientEstimate:
    if shifts.stage != Stage.PRODUCTION:
        raise ValueError("only fresh production samples may form the training gradient")
    means = np.asarray(shifts.measurements.mean)
    if means.shape[:-2] != residual.values.shape:
        raise ValueError("production and residual example/repetition shapes must match")
    _, client, weights = coefficients(client, weights)
    if len(client) != means.shape[-3]:
        raise ValueError("client assignments must match the example axis")
    products = residual.values[..., :, None] * (means[..., 0] - means[..., 1]) / 2
    local = np.stack([products[..., client == i, :].mean(axis=-2) for i in range(len(weights))], axis=-2)
    return GradientEstimate(_readonly(local), _readonly(np.einsum("i,...ij->...j", weights, local)))


def _contexts(stage, method, round_index, client, *, shifts):
    seen, contexts = {}, []
    for site in client:
        if not isinstance(site, (int, np.integer)) or isinstance(site, (bool, np.bool_)) or site < 0:
            raise ValueError("client assignments must be nonnegative integers")
        site = int(site)
        example = seen.get(site, 0)
        seen[site] = example + 1
        identity = f"proxy-{site}" if stage in (Stage.VALIDATION_FORWARD, Stage.VALIDATION_SHIFT) else site
        if shifts:
            contexts.extend(ShotContext(stage, method, round_index, identity, example, angle, sign)
                            for angle in range(8) for sign in (1, -1))
        else:
            contexts.append(ShotContext(stage, method, round_index, identity, example))
    return tuple(contexts)


def sample_forward(sampled: SampledCircuit, x: ArrayLike, theta: ArrayLike, labels: ArrayLike,
                   shots: ArrayLike, client: ArrayLike, seed: int, *, method: str,
                   round_index: int = 0, stage: Stage = Stage.TRAIN_FORWARD,
                   noise: ReadoutNoise = ReadoutNoise(), replicate: int | None = None) -> SharedResidual:
    x, theta, _ = _batch(x, theta)
    labels = _labels(labels, len(x))
    if stage not in (Stage.TRAIN_FORWARD, Stage.VALIDATION_FORWARD):
        raise ValueError("forward requires a forward stage")
    if len(client) != len(x):
        raise ValueError("client assignments must match the example axis")
    stream = Stream.TRAIN_FORWARD if stage == Stage.TRAIN_FORWARD else Stream.VALIDATION
    address = () if replicate is None else (replicate,)
    random = rng(seed, stream, round_index, 0, *address)
    forward = sampled.measure(x, theta, shots, random, noise=noise,
                              contexts=_contexts(stage, method, round_index, client, shifts=False))
    return SharedResidual(forward, labels)


def sample_shifts(sampled: SampledCircuit, x: ArrayLike, theta: ArrayLike, shots: ArrayLike,
                  client: ArrayLike, seed: int, *, method: str,
                  round_index: int = 0, stage: Stage = Stage.PRODUCTION,
                  noise: ReadoutNoise = ReadoutNoise(), replicate: int | None = None) -> ShiftSamples:
    x, theta, _ = _batch(x, theta)
    streams = {Stage.PILOT: Stream.PILOTS, Stage.PRODUCTION: Stream.PRODUCTION,
               Stage.VALIDATION_SHIFT: Stream.VALIDATION}
    if stage not in streams:
        raise ValueError("shifts require pilot, production or validation_shift stage")
    if len(client) != len(x):
        raise ValueError("client assignments must match the example axis")
    counts = shot_counts(shots, (len(x), 8, 2))
    moved = np.broadcast_to(theta[:, None, None, :], (len(x), 8, 2, 8)).copy()
    for angle in range(8):
        moved[:, angle, 0, angle] += np.pi / 2
        moved[:, angle, 1, angle] -= np.pi / 2
    repeated_x = np.broadcast_to(x[:, None, None, :], (len(x), 8, 2, 4))
    address = () if replicate is None else (replicate,)
    random = rng(seed, streams[stage], round_index, 1, *address)
    measurements = sampled.measure(
        repeated_x.reshape(-1, 4), moved.reshape(-1, 8), counts.ravel(), random, noise=noise,
        contexts=_contexts(stage, method, round_index, client, shifts=True),
    )
    return ShiftSamples(ShotEstimate(
        np.asarray(measurements.plus_counts).reshape(len(x), 8, 2), counts
    ), stage)


@dataclass(frozen=True)
class ExactMoments:
    mean: np.ndarray
    covariance: np.ndarray


def _diagnostic_inputs(forward_f, shifted_f, labels, forward_shots, shift_shots, client, weights):
    f, shifted = np.asarray(forward_f, dtype=float), np.asarray(shifted_f, dtype=float)
    c, _, _ = coefficients(client, weights)
    if f.shape != (len(c),) or shifted.shape != (len(c), 8, 2):
        raise ValueError("exact means must have shapes (examples,) and (examples,8,2)")
    if not np.isfinite(f).all() or not np.isfinite(shifted).all() or np.any(np.abs(f) > 1) or np.any(np.abs(shifted) > 1):
        raise ValueError("exact expectations must be finite and in [-1,1]")
    y = _labels(labels, len(c))
    n = shot_counts(forward_shots, f.shape)
    s = shot_counts(shift_shots, shifted.shape)
    g = (shifted[..., 0] - shifted[..., 1]) / 2
    d = np.sum((1 - shifted**2) / s, axis=-1) / 4
    return c, f - y, (1 - f**2) / n, g, d


def full_covariance(forward_f: ArrayLike, shifted_f: ArrayLike, labels: ArrayLike,
                    forward_shots: ArrayLike, shift_shots: ArrayLike,
                    client: ArrayLike, weights: ArrayLike) -> ExactMoments:
    """Offline only. Fixed nonadaptive counts and fixed examples, including forward noise."""
    c, e, variance, g, d = _diagnostic_inputs(
        forward_f, shifted_f, labels, forward_shots, shift_shots, client, weights
    )
    covariance = np.diag(np.sum((c**2 * (e**2 + variance))[:, None] * d, axis=0))
    covariance += np.einsum("e,ej,ek->jk", c**2 * variance, g, g)
    return ExactMoments(np.einsum("e,e,ej->j", c, e, g), covariance)


def conditional_covariance(residual: SharedResidual, shifted_f: ArrayLike,
                           shift_shots: ArrayLike, client: ArrayLike,
                           weights: ArrayLike) -> ExactMoments:
    """Offline production covariance conditioned on a single frozen forward realization."""
    r = residual.values
    if r.ndim != 1:
        raise ValueError("conditional covariance needs one frozen forward realization")
    zeros = np.zeros(len(r))
    c, _, _, g, d = _diagnostic_inputs(
        zeros, shifted_f, np.ones(len(r)), np.ones(len(r), dtype=int), shift_shots, client, weights
    )
    return ExactMoments(np.einsum("e,e,ej->j", c, r, g),
                        np.diag(np.sum((c * r)[:, None] ** 2 * d, axis=0)))

