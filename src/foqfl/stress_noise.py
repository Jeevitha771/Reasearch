"""Opt-in stationary mixed-state circuit and validation checks for phase 13."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager

import numpy as np

from .quantum import ReadoutNoise, _batch, simulation_scope, squared_loss
from .randomness import Stream, rng
from .sampling import ShotEstimate, ShotLedger, shot_counts


LOW_NOISE = 0.005
HIGH_NOISE = 0.02
READOUT_NOISE = ReadoutNoise(0.02)


@contextmanager
def mixed_scopes():
    with ExitStack() as stack:
        yield {p: stack.enter_context(simulation_scope(depolarizing=p)) for p in (LOW_NOISE, HIGH_NOISE)}


def site_noise(hospitals, assignment):
    """Assign severe noise to the high or low end of the training prevalence ranks."""
    if assignment not in ("aligned", "reversed"):
        raise ValueError("invalid noise assignment")
    prevalence = [float(np.mean(site.rows.labels == 1)) for site in hospitals]
    order = sorted(range(len(hospitals)), key=lambda i: (prevalence[i], i))
    severe_count = len(order) // 2
    severe = set(order[-severe_count:] if assignment == "aligned" else order[:severe_count])
    return tuple(HIGH_NOISE if i in severe else LOW_NOISE for i in range(len(order)))


class SiteSampler:
    """Group one logical shot request by noise profile and preserve cell order."""

    def __init__(self, scopes, profiles):
        self._samplers = {p: scope.new_sampler() for p, scope in scopes.items()}
        self._profiles = dict(enumerate(profiles)) | {"proxy-0": LOW_NOISE}
        self.ledger = ShotLedger()

    def measure(self, x, theta, shots, random, *, noise, contexts):
        x, theta, _ = _batch(x, theta)
        counts = shot_counts(shots, (len(x),))
        if len(contexts) != len(x):
            raise ValueError("one shot context is required per circuit")
        groups = defaultdict(list)
        for i, ctx in enumerate(contexts):
            groups[self._profiles[ctx.client]].append(i)
        plus = np.empty(len(x), dtype=np.int64)
        for profile, indices in groups.items():
            estimate = self._samplers[profile].measure(
                x[indices], theta[indices], counts[indices], random,
                noise=noise, contexts=tuple(contexts[i] for i in indices),
            )
            plus[indices] = estimate.plus_counts
        result = ShotEstimate(plus, counts)
        self.ledger.record(result, contexts)
        return result


def noisy_expectations(scopes, x, theta, cell_profiles):
    """Exact offline values in the same model used for measured training."""
    forward = np.empty(len(x))
    shifted = np.empty((len(x), 8, 2))
    profiles = np.asarray(cell_profiles)
    for p in np.unique(profiles):
        rows = profiles == p
        exact = scopes[p].exact
        forward[rows] = exact.f(x[rows], theta, noise=READOUT_NOISE)
        shifted[rows] = exact.shifted(x[rows], theta, noise=READOUT_NOISE)
    return forward, shifted


def check_noise(seed=11):
    """Check zero channel, noisy shift rule, and independent seeded outcome draws."""
    features = rng(seed, Stream.SPLIT, 13).uniform(-1, 1, (3, 4))
    theta = rng(seed, Stream.INITIALIZATION, 13).uniform(-1, 1, 8)
    labels = np.asarray([1, -1, 1])
    with simulation_scope() as ideal, simulation_scope(depolarizing=0.) as zero:
        zero_errors = {
            "expectation": float(np.max(np.abs(ideal.exact.f(features, theta) - zero.exact.f(features, theta)))),
            "shifted": float(np.max(np.abs(ideal.exact.shifted(features, theta) - zero.exact.shifted(features, theta)))),
            "gradient": float(np.max(np.abs(
                ideal.exact.loss_gradient(features, theta, labels) - zero.exact.loss_gradient(features, theta, labels)
            ))),
        }
    if max(zero_errors.values()) > 1e-12:
        raise RuntimeError("zero-noise default.mixed did not match default.qubit")
    report = {}
    with mixed_scopes() as scopes:
        for p, scope in scopes.items():
            exact = scope.exact
            steps = 1e-5 * np.eye(8)
            differences, loss_differences = [], []
            for step in steps:
                plus = exact.f(features, theta + step, noise=READOUT_NOISE)
                minus = exact.f(features, theta - step, noise=READOUT_NOISE)
                differences.append((plus - minus) / (2e-5))
                loss_differences.append((squared_loss(plus, labels) - squared_loss(minus, labels)) / (2e-5))
            expectation = exact.f(features, theta, noise=READOUT_NOISE)
            errors = {
                "expectation_derivative": float(np.max(np.abs(
                    exact.gradient(features, theta, noise=READOUT_NOISE) - np.array(differences).T
                ))),
                "loss_gradient": float(np.max(np.abs(
                    exact.loss_gradient(features, theta, labels, noise=READOUT_NOISE)
                    - np.array(loss_differences).T
                ))),
            }
            if max(errors.values()) > 2e-8:
                raise RuntimeError("noisy parameter shifts did not match central differences")
            estimates = [
                scope.new_sampler().measure(features, theta, 20000, rng(seed, Stream.PRODUCTION, 13),
                                            noise=READOUT_NOISE)
                for _ in range(2)
            ]
            z = np.abs(estimates[0].mean - expectation) / np.sqrt((1 - expectation**2) / 20000)
            if not np.array_equal(estimates[0].plus_counts, estimates[1].plus_counts) or np.any(z > 6):
                raise RuntimeError("seeded noisy draws failed reproducibility or finite-shot moment check")
            report[p] = {"max_errors": errors, "max_sampling_standard_errors": float(z.max()),
                         "sampling_shots": scope.stats.measurement_shots,
                         "offline_exact_settings": scope.stats.diagnostic_settings,
                         "offline_exact_seconds": scope.stats.diagnostic_simulation_seconds}
    return {"status": "passed", "zero_noise_max_errors": zero_errors, "noisy_checks": report}
