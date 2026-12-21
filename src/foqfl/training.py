"""Resumable WDBC pilot with immutable round checkpoints."""

from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

from .config import Method, RunConfig
from .data import LabeledRows, PreparedData, load_wdbc, preprocess, split_wdbc
from .federated import run_round
from .partitions import Partition, partition
from .quantum import simulation_scope
from .randomness import Stream, rng
from .runs import code_version


EVALUATION_SIZE = 60
EVALUATION_DRAW = 2**32 - 1
FALLBACKS = ("numerical_fallback", "rounding_fallback", "undefined_direction")


def _json(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=2)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _commit(path, value):
    """Publish a complete file with an atomic, exclusive directory operation."""
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=".pending-", delete=False) as file:
            pending = Path(file.name)
            file.write(_json(value) + "\n")
            file.flush()
            os.fsync(file.fileno())
        if os.name == "nt":
            # Windows rename is atomic on the same volume and rejects existing paths.
            os.rename(pending, path)
        else:
            os.link(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def validation_pools(data: PreparedData, config: RunConfig, seed: int) -> tuple[PreparedData, LabeledRows]:
    evaluation = data.validation_subset(seed, EVALUATION_SIZE, draw=EVALUATION_DRAW)
    proxy = data.validation.take(~np.isin(data.validation.indices, evaluation.indices))
    if set(evaluation.labels) != {-1, 1} or np.count_nonzero(proxy.labels == 1) < config.proxy_examples:
        raise ValueError("validation cannot supply the stratified curve and disjoint malignant proxy")
    return replace(data, validation=proxy), evaluation


def validation_metrics(labels, scores):
    positive = np.asarray(labels) == 1
    scores = np.asarray(scores, dtype=float)
    predicted = scores >= 0.5
    tn, fp, fn, tp = map(int, confusion_matrix(positive, predicted, labels=[False, True]).ravel())
    return {
        "average_precision": float(average_precision_score(positive, scores)),
        "malignant_recall": tp / (tp + fn),
        "macro_f1": float(f1_score(positive, predicted, labels=[False, True], average="macro", zero_division=0)),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "score_ties_at_half": int(np.count_nonzero(scores == 0.5)),
    }


def _evaluate(rows, theta):
    started = perf_counter()
    with simulation_scope() as scope:
        expectation = scope.exact.f(rows.angles, theta)
        stats = scope.stats
    return {
        "metrics": validation_metrics(rows.labels, (1 + expectation) / 2),
        "exact_settings": stats.diagnostic_settings,
        "device_batches": stats.device_batches,
        "seconds": perf_counter() - started,
    }


def _validate_round_chain(arm, seed, method, config, initial_theta):
    files = sorted(arm.glob("round-*.json"))
    if len(files) > config.rounds:
        raise ValueError(f"extra checkpoint files in {arm}")
    records, theta = [], initial_theta.tolist()
    for index, path in enumerate(files):
        if path.name != f"round-{index:04d}.json":
            raise ValueError(f"noncontiguous checkpoint sequence in {arm}")
        record = _read(path)
        summary = record["round"]
        if (
            summary["seed"] != seed or summary["method"] != method.value
            or summary["round_index"] != index or summary["theta_old"] != theta
            or summary["total_shots"] != config.shots_per_round
        ):
            raise ValueError(f"checkpoint identity, budget or theta mismatch in {path}")
        theta = summary["theta_new"]
        records.append(record)
    return records, np.array(theta)


def _train_arm(folder, seed, method, config, data, evaluation, hospitals, initial_theta, stop_after):
    folder.mkdir(parents=True, exist_ok=True)
    records, theta = _validate_round_chain(folder, seed, method, config, initial_theta)
    for index in range(len(records), stop_after):
        initial = _evaluate(evaluation, theta) if index == 0 else None
        started = perf_counter()
        outcome = run_round(config, data, hospitals, theta, seed, method, round_index=index)
        training_seconds = perf_counter() - started
        theta = np.array(outcome.summary["theta_new"])
        record = {
            "round": outcome.summary, "training_seconds": training_seconds,
            "fallback_category": outcome.summary["allocation"]["status"]
            if outcome.summary["allocation"]["status"] in FALLBACKS else None,
            "initial_validation": initial, "validation": _evaluate(evaluation, theta),
            "ledger": [{"kind": type(entry).__name__, **asdict(entry)} for entry in outcome.ledger.entries],
        }
        _commit(folder / f"round-{index:04d}.json", record)
        records.append(record)
    return records


def _summarize_arm(records):
    curve = [records[0]["initial_validation"]] + [record["validation"] for record in records]
    rows = [record["round"] for record in records]
    return {
        "rounds_completed": len(rows), "shots": sum(row["total_shots"] for row in rows),
        "discarded_shots": sum(row["discarded_shots"] for row in rows),
        "stage_shots": {stage: sum(row["actual_stage_shots"][stage] for row in rows)
                        for stage in rows[0]["actual_stage_shots"]},
        "statuses": dict(Counter(row["allocation"]["status"] for row in rows)),
        "fallbacks": dict(Counter(record["fallback_category"] for record in records if record["fallback_category"])),
        "allocation_differs_from_own_uniform_reference": sum(
            row["allocation"]["shots"] != row["allocation"]["reference"] for row in rows
        ),
        "training_seconds": sum(record["training_seconds"] for record in records),
        "validation_seconds": sum(point["seconds"] for point in curve),
        "offline_validation_exact_settings": sum(point["exact_settings"] for point in curve),
        "offline_validation_device_batches": sum(point["device_batches"] for point in curve),
        "validation_curve": [{"updates": i, **point["metrics"]} for i, point in enumerate(curve)],
        "theta_final": rows[-1]["theta_new"],
    }


def _compare_endpoints(arms):
    result = {}
    for method in (Method.GUARDED, Method.TRACE_REFERENCE, Method.PRACTICAL_TRACE):
        current = arms[method]["validation_curve"][-1]
        result[method.value] = {}
        for baseline in (Method.UNIFORM_REFERENCE, Method.PRACTICAL_UNIFORM):
            reference = arms[baseline]["validation_curve"][-1]
            result[method.value][baseline.value] = {
                key: current[key] - reference[key] for key in ("average_precision", "malignant_recall", "macro_f1")
            }
    return result


def train_pilot(config: RunConfig, root: Path, *, stop_after: int | None = None,
                common_audit: dict | None = None) -> tuple[Path, dict]:
    stop_after = config.rounds if stop_after is None else stop_after
    if type(stop_after) is not int or not 1 <= stop_after <= config.rounds:
        raise ValueError("--stop-after must be within the configured rounds")
    config_digest = sha256(_json(asdict(config)).encode()).hexdigest()
    identity = {
        "experiment": "wdbc_training_pilot", "config": asdict(config), "config_sha256": config_digest,
        "code_version": code_version(), "partition": Partition.DIRICHLET.value,
        "evaluation_size": EVALUATION_SIZE, "evaluation_draw": EVALUATION_DRAW,
        "versions": {pkg: version(pkg) for pkg in ("numpy", "scipy", "scikit-learn", "pennylane", "cvxpy", "clarabel")},
        "python_version": list(sys.version_info[:3]),
        "common_state_audit_id": None if common_audit is None else common_audit["run_id"],
    }
    run_id = sha256(_json(identity).encode()).hexdigest()[:24]
    folder = Path(root) / config_digest[:16] / run_id
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    if not manifest.exists():
        _commit(manifest, {**identity, "run_id": run_id, "interpreter": sys.executable,
                           "metric_scope": "exploratory_development_validation",
                           "score_rule": "(1+f)/2, malignant at score >= 0.5",
                           "initialization": "uniform[-0.5,0.5], initialization stream address (0,)",
                           "rng_resume": "stream addresses derived from root seed and absolute round index"})
    saved_identity = _read(manifest)
    if any(_json(saved_identity[key]) != _json(value) for key, value in identity.items()):
        raise ValueError("existing run manifest does not match the requested identity")
    print(f"Training checkpoints in {folder}", flush=True)

    summary_file = folder / "summary.json"
    if summary_file.exists():
        return folder, _read(summary_file)

    source = load_wdbc()
    seeds, completed = {}, True
    for seed in config.seeds:
        prepared = preprocess(source, split_wdbc(source, seed))
        data, evaluation = validation_pools(prepared, config, seed)
        hospitals = partition(data.train, Partition.DIRICHLET, seed, config.clients,
                              alpha=config.label_skew_alpha).hospitals
        initial_theta = rng(seed, Stream.INITIALIZATION, 0).uniform(-0.5, 0.5, config.angles)
        arms, batch_digests = {}, None
        for method in Method:
            records = _train_arm(folder / f"seed-{seed}" / method.value, seed, method, config, data,
                                 evaluation, hospitals, initial_theta, stop_after)
            digests = [record["round"]["batch_digest"] for record in records]
            if batch_digests is None:
                batch_digests = digests
            else:
                shared = min(len(digests), len(batch_digests))
                if digests[:shared] != batch_digests[:shared]:
                    raise RuntimeError("training batch identities differ across methods")
            arms[method.value] = _summarize_arm(records)
            completed &= len(records) == config.rounds
            print(f"seed {seed} {method.value}: {len(records)}/{config.rounds} rounds", flush=True)
        seeds[seed] = {
            "validation_rows": len(evaluation.labels), "validation_malignant": int(np.sum(evaluation.labels == 1)),
            "proxy_rows": len(data.validation.labels), "proxy_malignant": int(np.sum(data.validation.labels == 1)),
            "curves_scope": "exploratory_development_validation", "arms": arms,
        }
        if all(arm["rounds_completed"] == config.rounds for arm in arms.values()):
            seeds[seed]["paired_endpoint_changes"] = _compare_endpoints(arms)
    guard = [seed["arms"][Method.GUARDED] for seed in seeds.values()]
    guard_rounds = sum(arm["rounds_completed"] for arm in guard)
    failures = {status: sum(arm["fallbacks"].get(status, 0) for arm in guard) for status in FALLBACKS}
    report = {
        "status": "complete" if completed else "partial", "run_id": run_id, "seeds": seeds,
        "total_training_shots": sum(arm["shots"] for seed in seeds.values() for arm in seed["arms"].values()),
        "numerical_and_rounding_fallback_rate": (failures["numerical_fallback"] + failures["rounding_fallback"]) / guard_rounds,
        "guarded_rounds": guard_rounds, "guarded_fallbacks": failures,
        "guarded_forced_uniform": sum(arm["statuses"].get("forced_uniform", 0) for arm in guard),
        "guarded_differs_from_own_uniform_reference": sum(
            arm["allocation_differs_from_own_uniform_reference"] for arm in guard
        ),
        "common_state_audit": common_audit,
    }
    if completed:
        _commit(summary_file, report)
    return folder, report
