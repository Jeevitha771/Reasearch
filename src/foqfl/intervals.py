"""Binomial confidence bounds and their image under the Pauli variance map."""

from dataclasses import dataclass
from enum import StrEnum
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import beta

from .sampling import ShotEstimate


class IntervalMethod(StrEnum):
    CLOPPER_PEARSON = "clopper_pearson"
    EMPIRICAL_BERNSTEIN = "empirical_bernstein"


def failure_probability(delta: float) -> float:
    if isinstance(delta, (bool, np.bool_)) or not isinstance(delta, Real) or not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError("delta must be finite and strictly between zero and one")
    if delta / 2 == 0:
        raise ValueError("delta is too small for floating-point tail probabilities")
    return float(delta)


def _frozen(value):
    value = np.array(value, dtype=float, copy=True)
    value.flags.writeable = False
    return value


@dataclass(frozen=True)
class Interval:
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self):
        lower, upper = np.asarray(self.lower, dtype=float), np.asarray(self.upper, dtype=float)
        if lower.shape != upper.shape or not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower > upper):
            raise ValueError("interval endpoints must be finite, aligned and ordered")
        object.__setattr__(self, "lower", _frozen(lower))
        object.__setattr__(self, "upper", _frozen(upper))

    @property
    def width(self):
        return self.upper - self.lower


def empirical_bernstein_radius(k: ArrayLike, m: ArrayLike, delta: float) -> np.ndarray:
    delta = failure_probability(delta)
    counts = ShotEstimate(k, m)
    m = np.asarray(counts.shots, dtype=float)
    if np.any(m < 2):
        raise ValueError("Empirical-Bernstein requires m >= 2")
    mean = np.asarray(counts.mean)
    sample_variance = m * (1 - mean**2) / (m - 1)
    log = np.log(4) - np.log(delta)
    return np.sqrt(2 * sample_variance * log / m) + 14 * log / (3 * (m - 1))


def probability_interval(k: ArrayLike, m: ArrayLike, delta: float, *,
                         method: IntervalMethod = IntervalMethod.CLOPPER_PEARSON) -> Interval:
    """Two-sided per-cell failure delta. Family correction is applied by the caller."""
    delta = failure_probability(delta)
    method = IntervalMethod(method)
    counts = ShotEstimate(k, m)
    k, m = np.asarray(counts.plus_counts, float), np.asarray(counts.shots, float)
    if method == IntervalMethod.CLOPPER_PEARSON:
        lower = np.where(k == 0, 0.0, beta.ppf(delta / 2, k, m - k + 1))
        # isf avoids forming 1-delta/2 when delta is small.
        upper = np.where(k == m, 1.0, beta.isf(delta / 2, k + 1, m - k))
    else:
        radius = empirical_bernstein_radius(counts.plus_counts, counts.shots, delta)
        mean = np.asarray(counts.mean)
        lower = (np.clip(mean - radius, -1, 1) + 1) / 2
        upper = (np.clip(mean + radius, -1, 1) + 1) / 2
    return Interval(lower, upper)


def pauli_variance_interval(probability: Interval) -> Interval:
    """Range of 4q(1-q) over a closed probability interval, including its maximum."""
    lower, upper = probability.lower, probability.upper
    if np.any(lower < 0) or np.any(upper > 1):
        raise ValueError("probability interval must lie in [0,1]")
    endpoints = np.stack((4 * lower * (1 - lower), 4 * upper * (1 - upper)))
    high = np.where((lower <= 0.5) & (upper >= 0.5), 1.0, endpoints.max(axis=0))
    return Interval(endpoints.min(axis=0), high)

