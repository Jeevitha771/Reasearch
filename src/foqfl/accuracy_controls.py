"""One paired round for two accuracy-weighted proxies and practical uniform."""

from dataclasses import asdict, replace
from enum import StrEnum
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np

from .config import Method, RunConfig, validate_seed
from .data import load_wdbc, preprocess, split_wdbc
from .federated import _audit_ledger, _expected_records, draw_round_batches, run_round
from .gradients import estimate_gradient, sample_forward, sample_shifts
from .partitions import Partition, partition
from .quantum import N_ANGLES, N_QUBITS, simulation_scope
from .randomness import Stream, rng
from .runs import code_version, reserve_folder
from .sampling import ShotContext, ShotRecord, Stage
from .training import _commit


ACCURACY_ROWS = 4
ACCURACY_SHOTS = 16


class AccuracyMethod(StrEnum):
    WEIGHTED_SUM = "daqfl_inspired_accuracy_sum"
    CLIENT_MEAN = "daqfl_inspired_accuracy_sum_div_clients"

    def divisor(self, clients: int) -> int:
        return clients if self == AccuracyMethod.CLIENT_MEAN else 1


def accuracy_weights(correct, size_weights):
    """Each site uses the same denominator, so normalized accuracy equals normalized hits."""
    correct = np.asarray(correct)
    if (correct.shape != size_weights.shape or correct.dtype.kind not in "iu"
            or np.any(correct < 0) or np.any(correct > ACCURACY_ROWS)):
        raise ValueError("invalid accuracy counts")
    return correct / correct.sum() if correct.any() else size_weights.copy()


def aggregate_accuracy(local_gradients, correct, size_weights, method: AccuracyMethod):
    weights = accuracy_weights(correct, size_weights)
    gradient = weights @ local_gradients / method.divisor(len(weights))
    return gradient, weights


def draw_accuracy_rows(hospitals, batches, seed, round_index):
    """Draw only from each hospital's training rows outside the current gradient batch."""
    subsets = []
    for site, (hospital, batch) in enumerate(zip(hospitals, batches, strict=True)):
        rows = hospital.rows
        eligible = np.flatnonzero(~np.isin(rows.indices, batch.indices))
        if len(eligible) < ACCURACY_ROWS:
            raise ValueError(f"site {site} needs {ACCURACY_ROWS} training rows beyond its gradient batch")
        random = rng(seed, Stream.ACCURACY_SUBSET, round_index, site)
        subsets.append(rows.take(random.choice(eligible, ACCURACY_ROWS, replace=False)))
    return tuple(subsets)


def sample_correct(sampled, subsets, theta, seed, method, round_index):
    """Score local accuracy with finite forward shots and a common 0.5 score threshold."""
    contexts = tuple(
        ShotContext(Stage.ACCURACY_FORWARD, method.value, round_index, site, example)
        for site in range(len(subsets)) for example in range(ACCURACY_ROWS)
    )
    features = np.concatenate([rows.angles for rows in subsets])
    labels = np.concatenate([rows.labels for rows in subsets])
    forward = sampled.measure(
        features, theta, ACCURACY_SHOTS, rng(seed, Stream.ACCURACY_FORWARD, round_index), contexts=contexts,
    )
    # Integer comparison gives malignant on a tie, exactly as score >= 0.5.
    predictions = np.where(2 * forward.plus_counts >= ACCURACY_SHOTS, 1, -1)
    return (predictions == labels).reshape(len(subsets), ACCURACY_ROWS).sum(axis=1)


def run_accuracy_round(config: RunConfig, hospitals, theta, seed: int, method: AccuracyMethod,
                       *, round_index: int = 0):
    """Measure one accuracy control. The caller supplies only local training rows."""
    validate_seed(seed)
    if seed not in config.seeds:
        raise ValueError("seed must appear in the config")
    if type(round_index) is not int or not 0 <= round_index < config.rounds:
        raise ValueError("round_index must be within the configured rounds")
    if (config.qubits, config.angles) != (N_QUBITS, N_ANGLES):
        raise ValueError("the round requires the four-qubit, eight-angle circuit")
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (N_ANGLES,) or not np.isfinite(theta).all():
        raise ValueError("theta must be a finite eight-angle vector")
    if len(hospitals) != config.clients or any(
        len(site.rows.labels) < config.batch_size + ACCURACY_ROWS for site in hospitals
    ):
        raise ValueError("each hospital needs a full gradient batch and four distinct accuracy rows")
    method = AccuracyMethod(method)
    practical = config.budget(Method.PRACTICAL_UNIFORM)
    accuracy_cost = config.clients * ACCURACY_ROWS * ACCURACY_SHOTS
    budget = replace(practical, production=practical.production - accuracy_cost)
    if budget.production < budget.cells * config.min_production_per_sign:
        raise ValueError("budget cannot pay for accuracy and minimum production counts")
    counts = np.asarray(budget.reference(round_index)).reshape(-1, config.angles, 2)

    sizes = np.asarray([len(site.rows.labels) for site in hospitals])
    size_weights = sizes / sizes.sum()
    batches = draw_round_batches(config, hospitals, seed, round_index)
    subsets = draw_accuracy_rows(hospitals, batches, seed, round_index)
    features = np.concatenate([batch.angles for batch in batches])
    labels = np.concatenate([batch.labels for batch in batches])
    client = np.repeat(np.arange(config.clients), config.batch_size)
    measurement = dict(method=method.value, round_index=round_index)

    with simulation_scope() as scope:
        sampled = scope.sampled
        correct = sample_correct(sampled, subsets, theta, seed, method, round_index)
        residual = sample_forward(sampled, features, theta, labels, config.forward_shots, client, seed,
                                  **measurement)
        shifts = sample_shifts(sampled, features, theta, counts, client, seed, **measurement)
        fixed = estimate_gradient(residual, shifts, client, size_weights)
        gradient, weights = aggregate_accuracy(fixed.local, correct, size_weights, method)

        expected = _expected_records(config, budget, counts)
        expected.update({
            (Stage.ACCURACY_FORWARD, site, example, None, None): ACCURACY_SHOTS
            for site in range(config.clients) for example in range(ACCURACY_ROWS)
        })
        ledger = sampled.ledger
        stage_shots = _audit_ledger(ledger, expected, set(), method, round_index)
        if (stage_shots[Stage.ACCURACY_FORWARD] != accuracy_cost
                or stage_shots[Stage.PRODUCTION] != budget.production
                or sum(stage_shots.values()) != ledger.total_shots
                or ledger.total_shots != scope.stats.measurement_shots
                or ledger.total_shots != config.shots_per_round
                or scope.stats.diagnostic_settings != 0):
            raise RuntimeError("accuracy control shot accounting failed")

    batch_digest = sha256(json.dumps([batch.indices.tolist() for batch in batches]).encode()).hexdigest()
    subset_digest = sha256(json.dumps([rows.indices.tolist() for rows in subsets]).encode()).hexdigest()
    divisor = method.divisor(config.clients)
    summary = {
        "method": method.value, "seed": seed, "round_index": round_index,
        "batch_digest": batch_digest, "accuracy_subset_digest": subset_digest,
        "client_sizes": sizes.tolist(), "accuracy": (correct / ACCURACY_ROWS).tolist(),
        "accuracy_weights": weights.tolist(), "all_zero_fallback": not bool(correct.any()),
        "divisor": divisor, "learning_rate": config.learning_rate,
        "learning_rate_after_division": config.learning_rate / divisor,
        "gradient": gradient.tolist(), "theta_old": theta.tolist(),
        "theta_new": (theta - config.learning_rate * gradient).tolist(),
        "size_weighted_gradient_on_same_shots": fixed.global_gradient.tolist(),
        "actual_stage_shots": stage_shots, "total_shots": ledger.total_shots,
        "production_counts": counts.ravel().tolist(),
    }
    return summary, ledger


def measured_outcomes(ledger, stage):
    return [(entry.actual_shots, entry.plus_counts) for entry in ledger.entries
            if isinstance(entry, ShotRecord) and entry.context.stage == stage]


def save_accuracy_smoke(config: RunConfig, root: Path, seed: int) -> Path:
    """Run one seed and one common-state comparison at the configured total budget."""
    validate_seed(seed)
    if seed not in config.seeds:
        raise ValueError("seed must appear in the config")
    source = load_wdbc()
    data = preprocess(source, split_wdbc(source, seed))
    hospitals = partition(data.train, Partition.DIRICHLET, seed, config.clients,
                          alpha=config.label_skew_alpha).hospitals
    theta = rng(seed, Stream.INITIALIZATION, 0).uniform(-0.5, 0.5, config.angles)
    fixed = run_round(config, data, hospitals, theta, seed, Method.PRACTICAL_UNIFORM)
    weighted, sum_ledger = run_accuracy_round(config, hospitals, theta, seed, AccuracyMethod.WEIGHTED_SUM)
    divided, div_ledger = run_accuracy_round(config, hospitals, theta, seed, AccuracyMethod.CLIENT_MEAN)
    if any(weighted[key] != divided[key] for key in ("theta_old", "accuracy_subset_digest", "accuracy_weights")):
        raise RuntimeError("accuracy controls did not share initialization, subsets and weights")
    for stage in (Stage.ACCURACY_FORWARD, Stage.TRAIN_FORWARD, Stage.PRODUCTION):
        if measured_outcomes(sum_ledger, stage) != measured_outcomes(div_ledger, stage):
            raise RuntimeError(f"shared outcomes differ at {stage}")
    if (weighted["theta_old"] != fixed.summary["theta_old"]
            or len({row["batch_digest"] for row in (fixed.summary, weighted, divided)}) != 1
            or measured_outcomes(sum_ledger, Stage.TRAIN_FORWARD)
            != measured_outcomes(fixed.ledger, Stage.TRAIN_FORWARD)):
        raise RuntimeError("comparison did not share initialization, gradient batches and forward shots")

    fixed_gradient = np.asarray(fixed.summary["gradient"])
    sum_gradient = np.asarray(weighted["gradient"])
    divided_gradient = np.asarray(divided["gradient"])
    adjusted_learning_rate = config.learning_rate * divided["divisor"]
    sum_step = config.learning_rate * sum_gradient
    divided_step = config.learning_rate * divided_gradient
    matched_step = adjusted_learning_rate * divided_gradient
    np.testing.assert_allclose(matched_step, sum_step, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(theta - matched_step, weighted["theta_new"], rtol=1e-14, atol=1e-15)
    matched_fixed = np.asarray(weighted["size_weighted_gradient_on_same_shots"])
    report = {
        "status": "passed",
        "total_measured_shots": sum(ledger.total_shots for ledger in (fixed.ledger, sum_ledger, div_ledger)),
        "matched_step": {
            "sum_learning_rate": config.learning_rate,
            "divided_control_adjusted_learning_rate": adjusted_learning_rate,
            "max_abs_step_difference": float(np.max(np.abs(matched_step - sum_step))),
            "extra_measurements": 0,
        },
        "step_norms": {
            Method.PRACTICAL_UNIFORM: float(np.linalg.norm(config.learning_rate * fixed_gradient)),
            AccuracyMethod.WEIGHTED_SUM: float(np.linalg.norm(sum_step)),
            AccuracyMethod.CLIENT_MEAN: float(np.linalg.norm(divided_step)),
        },
        "same_shot_reweighting": {
            "scope": "training-size weighting of the already measured accuracy-control local gradients",
            "sum_minus_size_weighted_gradient_norm": float(np.linalg.norm(sum_gradient - matched_fixed)),
            "extra_measurements": 0,
        },
    }
    identity = {
        "experiment": "accuracy_smoke", "config": asdict(config), "seed": seed, "round_index": 0,
        "methods": [Method.PRACTICAL_UNIFORM, *AccuracyMethod], "code_version": code_version(),
        "partition": Partition.DIRICHLET, "accuracy_rows_per_client": ACCURACY_ROWS,
        "accuracy_shots_per_row": ACCURACY_SHOTS, "malignant_threshold": 0.5,
        "zero_accuracy_weights": "training_size",
    }
    output = reserve_folder(root, identity)
    _commit(output / "manifest.json", {
        **identity, "run_id": output.name, "python": sys.version.split()[0],
        "versions": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pennylane")},
        "scope": "CPU WDBC simulation, no development or test evaluation", "source_fidelity": "unverified",
    })
    for row, ledger in ((fixed.summary, fixed.ledger), (weighted, sum_ledger), (divided, div_ledger)):
        _commit(output / f"{row['method']}.json", row)
        ledger.save(output / f"{row['method']}.jsonl")
    _commit(output / "summary.json", report)
    return output
