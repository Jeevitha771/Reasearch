"""Registry and paired two-round comparison for the WDBC controls."""

from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit

from .accuracy_controls import AccuracyMethod
from .adaptive import DECAY, PRIORITY_LIMITS, REGULARIZER
from .config import AdaptiveMethod, Method, RunConfig, validate_seed
from .data import load_wdbc, preprocess, split_wdbc
from .federated import draw_round_batches, run_round
from .partitions import Partition, partition
from .randomness import Stream, rng
from .runs import code_version, reserve_folder
from .training import _commit, _evaluate, validation_metrics, validation_pools


LOGISTIC = "fedavg_logistic"
SMOKE_ROUNDS = 2
METHOD_REGISTRY = {
    Method.GUARDED: "global trace with a directional box guard",
    Method.UNIFORM_REFERENCE: "uniform with matched pilot and direction costs",
    Method.TRACE_REFERENCE: "global square-root trace with matched direction cost",
    Method.PRACTICAL_TRACE: "global square-root trace with pilot cost only",
    Method.PRACTICAL_UNIFORM: "uniform with forward cost only",
    AdaptiveMethod.COORDINATE_EMA: "previous gradient and variance EMAs with forward cost only",
    AdaptiveMethod.WITHIN_CLIENT: "equal client quotas then local square-root trace with pilot cost",
    LOGISTIC: "sample-weighted averaging of local logistic models",
    AccuracyMethod.WEIGHTED_SUM: "accuracy-smoke only, normalized accuracy-weighted sum",
    AccuracyMethod.CLIENT_MEAN: "accuracy-smoke only, normalized accuracy-weighted sum divided by clients",
}


def logistic_fedavg(parameters, batches, sizes, learning_rate):
    """One local cross-entropy SGD step per site, then training-size weighted model averaging."""
    parameters = np.asarray(parameters, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    if sizes.shape != (len(batches),) or not len(batches) or np.any(sizes <= 0) or not np.isfinite(sizes).all():
        raise ValueError("one positive training size is required per hospital")
    models = []
    for rows in batches:
        if not len(rows.labels) or not np.isin(rows.labels, (-1, 1)).all():
            raise ValueError("each hospital must supply a nonempty signed-label batch")
        design = np.column_stack((rows.angles, np.ones(len(rows.labels))))
        residual = expit(design @ parameters) - (rows.labels == 1)
        models.append(parameters - learning_rate * (design.T @ residual) / len(rows.labels))
    return np.average(models, weights=sizes, axis=0)


def _classical(config, hospitals, evaluation, seed):
    parameters = np.zeros(hospitals[0].rows.angles.shape[1] + 1)
    sizes = [len(site.rows.labels) for site in hospitals]
    records = []
    for index in range(SMOKE_ROUNDS):
        batches = draw_round_batches(config, hospitals, seed, index)
        indices = [batch.indices.tolist() for batch in batches]
        updated = logistic_fedavg(parameters, batches, sizes, config.learning_rate)
        records.append({
            "round_index": index, "batch_digest": sha256(json.dumps(indices).encode()).hexdigest(),
            "parameters_before": parameters.tolist(), "parameters_after": updated.tolist(),
            "client_sizes": sizes, "total_shots": None,
        })
        parameters = updated
    scores = expit(evaluation.angles @ parameters[:-1] + parameters[-1])
    return records, {
        "parameters": int(parameters.size), "communication_rounds": len(records), "quantum_shots": None,
        "validation": {"metrics": validation_metrics(evaluation.labels, scores)},
    }


def _quantum(config, data, hospitals, evaluation, initial, seed, method, output):
    theta, history = initial, None
    records = []
    for index in range(SMOKE_ROUNDS):
        result = run_round(config, data, hospitals, theta, seed, method, round_index=index, history=history)
        row = result.summary
        result.ledger.save(output / f"{method}-round-{index}.jsonl")
        records.append(row)
        theta = np.asarray(row["theta_new"])
        history = result.history
    return records, {
        "parameters": int(theta.size), "communication_rounds": len(records),
        "quantum_shots": sum(row["total_shots"] for row in records),
        "production_by_client": [
            np.asarray(row["allocation"]["shots"]).reshape(config.clients, -1).sum(axis=1).tolist()
            for row in records
        ],
        "validation": _evaluate(evaluation, theta),
    }


def _verify_pairing(records, config):
    quantum = [m for m in records if m != LOGISTIC]
    common = records[Method.PRACTICAL_UNIFORM][0]
    for method in quantum:
        first = records[method][0]
        if (first["theta_old"] != common["theta_old"]
                or first["forward_positive_counts"] != common["forward_positive_counts"]):
            raise RuntimeError("quantum initialization or paired forward outcomes differ")
    for index in range(SMOKE_ROUNDS):
        if len({arm[index]["batch_digest"] for arm in records.values()}) != 1:
            raise RuntimeError("unpaired training draws")
        for method in quantum:
            row = records[method][index]
            if row["total_shots"] != config.shots_per_round:
                raise RuntimeError("unequal round cost")
            if method == AdaptiveMethod.WITHIN_CLIENT:
                by_site = np.asarray(row["allocation"]["shots"]).reshape(config.clients, -1).sum(axis=1)
                if np.ptp(by_site) > 1:
                    raise RuntimeError("unequal client quotas")
    # An empirical difference in schedules does not imply a performance difference.
    differences = {}
    for a, b in combinations(quantum, 2):
        differences[f"{a}_vs_{b}"] = [
            int(np.count_nonzero(np.asarray(left["allocation"]["shots"]) != right["allocation"]["shots"]))
            for left, right in zip(records[a], records[b], strict=True)
        ]
    return differences


def save_controls_smoke(config: RunConfig, root: Path, seed: int) -> Path:
    validate_seed(seed)
    if seed not in config.seeds or config.rounds < SMOKE_ROUNDS:
        raise ValueError("controls-smoke needs a configured seed and at least two rounds")
    source = load_wdbc()
    prepared = preprocess(source, split_wdbc(source, seed))
    data, evaluation = validation_pools(prepared, config, seed)
    hospitals = partition(data.train, Partition.DIRICHLET, seed, config.clients,
                          alpha=config.label_skew_alpha).hospitals
    initial = rng(seed, Stream.INITIALIZATION, 0).uniform(-0.5, 0.5, config.angles)
    quantum = [*Method, *AdaptiveMethod]
    identity = {
        "experiment": "paired_controls_smoke", "config": asdict(config), "seed": seed,
        "rounds": SMOKE_ROUNDS, "partition": Partition.DIRICHLET, "methods": [*quantum, LOGISTIC],
        "ema": {"decay": DECAY, "regularizer": REGULARIZER, "priority_limits": PRIORITY_LIMITS},
        "code_version": code_version(),
    }
    output = reserve_folder(root, identity)
    _commit(output / "manifest.json", {
        **identity, "run_id": output.name, "method_registry": METHOD_REGISTRY,
        "python": sys.version.split()[0], "versions": {p: version(p) for p in
            ("numpy", "scipy", "scikit-learn", "pennylane", "cvxpy", "clarabel")},
        "scope": "CPU WDBC simulation, exploratory development validation",
        "evaluation_size": len(evaluation.labels), "classical_shots": "N/A (JSON null)",
    })
    records, arms = {}, {}
    for method in [LOGISTIC, *quantum]:
        started = perf_counter()
        if method == LOGISTIC:
            rounds, summary = _classical(config, hospitals, evaluation, seed)
        else:
            rounds, summary = _quantum(config, data, hospitals, evaluation, initial, seed, method, output)
        summary["elapsed_seconds_including_validation"] = perf_counter() - started
        records[method], arms[method] = rounds, summary
        _commit(output / f"{method}.json", rounds)
    differences = _verify_pairing(records, config)
    _commit(output / "summary.json", {
        "status": "passed", "arms": arms, "different_production_cells_by_round": differences,
        "total_quantum_shots": sum(arms[m]["quantum_shots"] for m in quantum),
        "offline_exact_settings": sum(arms[m]["validation"]["exact_settings"] for m in quantum),
        "offline_exact_seconds": sum(arms[m]["validation"]["seconds"] for m in quantum),
        "classical_minus_quantum_parameters": arms[LOGISTIC]["parameters"] - initial.size,
    })
    return output
