"""Independent fixed-budget heuristics for the paired controls experiment."""

from dataclasses import dataclass

import numpy as np

from .config import Budget
from .gradients import coefficients
from .scheduler import allocate, uniform_reference


DECAY = 0.9
REGULARIZER = 1e-3
PRIORITY_LIMITS = (0.25, 16.0)


@dataclass(frozen=True)
class CoordinateHistory:
    """One trajectory's completed updates. Empty history starts a new run."""

    seed: int
    steps: int = 0
    gradient: tuple[float, ...] = ()
    variance: tuple[float, ...] = ()

    def updated(self, gradient, variance):
        g = np.asarray(gradient, dtype=float)
        v = np.asarray(variance, dtype=float)
        if (g.ndim != 1 or not len(g) or v.shape != g.shape or np.any(v < 0)
                or not np.isfinite(g).all() or not np.isfinite(v).all()
                or (self.steps and len(g) != len(self.gradient))):
            raise ValueError("expected aligned finite gradients and nonnegative variances")
        # Pauli residual magnitude is at most 2. The unbiased binary sample
        # variance is at most 2 for counts >= 2, with two signs per angle.
        g = np.clip(g, -2., 2.)
        v = np.minimum(v, 4.)
        if self.steps:
            g = DECAY * np.asarray(self.gradient) + (1 - DECAY) * g
            v = DECAY * np.asarray(self.variance) + (1 - DECAY) * v
        return CoordinateHistory(self.seed, self.steps + 1, tuple(g.tolist()), tuple(v.tolist()))

    def counts(self, budget: Budget, angles: int, minimum: int, seed: int, round_index: int):
        if self.seed != seed or self.steps != round_index:
            raise ValueError("EMA history must match the seed and completed rounds")
        if budget.cells % (2 * angles) or budget.production < minimum * budget.cells:
            raise ValueError("invalid coordinate budget")
        reference = np.asarray(budget.reference(round_index))
        if not self.steps:
            return reference
        if len(self.gradient) != angles or len(self.variance) != angles:
            raise ValueError("EMA history must match the model dimension")
        priorities = np.clip(
            np.asarray(self.variance) / (np.square(self.gradient) + REGULARIZER), *PRIORITY_LIMITS,
        )
        if np.ptp(priorities) == 0:
            return reference
        # Distribute the surplus by largest remainders, then balance every
        # coordinate across examples and signs in a rotating order.
        surplus = budget.production - minimum * budget.cells
        quotas = surplus * priorities / priorities.sum()
        extras = np.floor(quotas).astype(int)
        leftover = surplus - int(extras.sum())
        extras[np.argsort(extras - quotas, kind="stable")[:leftover]] += 1
        counts = np.empty((budget.cells // (2 * angles), angles, 2), dtype=int)
        cells = budget.cells // angles
        for j, extra in enumerate(extras):
            counts[:, j, :] = uniform_reference(
                minimum * cells + int(extra), cells, minimum=minimum, round_index=round_index,
            ).reshape(-1, 2)
        return counts.ravel()


def variance_observation(residual, production, client, weights):
    """Per-coordinate variance coefficient at one shot per cell, estimated after production."""
    c, _, _ = coefficients(client, weights)
    samples = production.measurements
    n = samples.shots
    if np.any(n < 2):
        raise ValueError("sample variance requires at least two shots")
    per_shot = (1 - samples.mean ** 2) * n / (n - 1)
    scale = ((c * residual.values) / 2) ** 2
    return (scale[:, None, None] * per_shot).sum(axis=(0, 2))


def within_client_counts(trace, budget: Budget, clients: int, minimum: int, round_index: int):
    """Equal site quotas, then solve the bounded trace problem separately at each site."""
    if budget.cells % clients or np.shape(trace) != (budget.cells,):
        raise ValueError("trace must cover equal numbers of cells per client")
    cells = budget.cells // clients
    quotas = uniform_reference(budget.production, clients, minimum=cells * minimum, round_index=round_index)
    groups = np.asarray(trace).reshape(clients, cells)
    counts = []
    for group, quota in zip(groups, quotas, strict=True):
        if not group.any():
            shots = uniform_reference(int(quota), cells, minimum=minimum, round_index=round_index)
        else:
            shots = allocate(group, int(quota), minimum=minimum, mode="sqrt").shots
        counts.append(shots)
    return np.concatenate(counts)
