"""Independent Z-readout circuits for one-vs-rest CTG squared error."""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support

from .ctg_data import CLASS_NAMES, CODES, PATHOLOGICAL
from .quantum import simulation_scope
from .randomness import Stream, rng
from .sampling import ShotContext


READOUTS = (1, 2, 3)


@dataclass(frozen=True)
class OutputShotContext(ShotContext):
    output: int = 0


class OutputSampler:
    def __init__(self, sampled, output):
        self.sampled = sampled
        self.output = output

    @property
    def ledger(self):
        return self.sampled.ledger

    def measure(self, x, theta, shots, random, *, noise, contexts):
        tagged = tuple(OutputShotContext(**asdict(ctx), output=self.output) for ctx in contexts)
        return self.sampled.measure(x, theta, shots, random, noise=noise, contexts=tagged)


@contextmanager
def ctg_scopes():
    with ExitStack() as stack:
        yield tuple(stack.enter_context(simulation_scope(readout=wire)) for wire in READOUTS)


def targets(labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels, CODES).all():
        raise ValueError("CTG labels must be a vector of NSP codes 1, 2 and 3")
    return np.where(labels[:, None] == CODES, 1, -1)


def exact_outputs(scopes, angles, theta):
    return np.column_stack([scope.exact.f(angles, theta) for scope in scopes])


def exact_derivatives(scopes, angles, theta):
    return np.stack([scope.exact.gradient(angles, theta) for scope in scopes], axis=1)


def exact_loss(scopes, angles, theta, labels):
    residual = exact_outputs(scopes, angles, theta) - targets(labels)
    return np.sum(residual**2, axis=-1) / 2


def per_class_metrics(labels, scores):
    expected = targets(labels) == 1
    if not expected.any(axis=0).all():
        raise ValueError("development scoring requires all three CTG classes")
    scores = np.asarray(scores, dtype=float)
    if scores.shape != expected.shape or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("CTG scores must be finite [0,1] vectors with three outputs")
    predicted = np.asarray(CODES)[np.argmax(scores, axis=1)]
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=CODES, average=None, zero_division=0,
    )
    per_class = {
        name: dict(precision=float(precision[i]), recall=float(recall[i]), f1=float(f1[i]),
                   average_precision=float(average_precision_score(expected[:, i], scores[:, i])),
                   support=int(support[i]))
        for i, name in enumerate(CLASS_NAMES)
    }
    return {
        "per_class": per_class, "macro_f1": float(np.mean(f1)),
        "pathological_ap": per_class[CLASS_NAMES[PATHOLOGICAL - 1]]["average_precision"],
        "confusion": confusion_matrix(labels, predicted, labels=CODES).tolist(),
    }


def check_ctg_derivatives(seed):
    x = rng(seed, Stream.SPLIT, 14, 2).uniform(-1., 1., (3, 4))
    theta = rng(seed, Stream.INITIALIZATION, 14, 2).uniform(-1., 1., 8)
    labels = np.asarray(CODES)
    epsilon = 1e-5
    with ctg_scopes() as offline:
        derivative = exact_derivatives(offline, x, theta)
        loss_gradient = np.sum((exact_outputs(offline, x, theta) - targets(labels))[..., None] * derivative,
                               axis=1)
        fd = np.stack([(exact_outputs(offline, x, theta + move) - exact_outputs(offline, x, theta - move))
                       / (2 * epsilon) for move in epsilon * np.eye(8)], axis=-1)
        loss_fd = np.column_stack([(exact_loss(offline, x, theta + move, labels)
                                    - exact_loss(offline, x, theta - move, labels)) / (2 * epsilon)
                                   for move in epsilon * np.eye(8)])
        d_error = np.max(np.abs(derivative - fd), axis=(0, 2))
        loss_error = float(np.max(np.abs(loss_gradient - loss_fd)))
        if max(*d_error, loss_error) > 2e-8:
            raise RuntimeError("CTG parameter shift failed its central difference check")
        return {
            "per_output_max_derivative_error": d_error.tolist(), "summed_loss_gradient_max_error": loss_error,
            "exact_settings": sum(scope.stats.diagnostic_settings for scope in offline),
            "exact_seconds": sum(scope.stats.diagnostic_simulation_seconds for scope in offline),
        }


def conditional_covariance(scale, exact_shifted, counts):
    """Axes are output, training example, angle and sign, all shots independent."""
    by_cell = scale * (1 - exact_shifted**2) / counts
    return np.diag(by_cell.sum(axis=(0, 1, 3)))
