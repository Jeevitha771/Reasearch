"""Run one fixed WDBC shard, sealing all trained models before holdout scoring."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from os import name as os_name
from pathlib import Path
from shutil import disk_usage
from time import perf_counter, time_ns
from types import SimpleNamespace

import numpy as np
from scipy.stats import t

from .config import Method
from .data import load_wdbc, preprocess, split_wdbc
from .evaluation_protocol import (
    METRICS, PRIMARY_BASELINE, SHARD, canonical_digest, digest, load_protocol, plan_config, planned_cells,
)
from .federated import _audit_ledger, _expected_records, draw_round_batches, run_round
from .partitions import Partition, partition
from .quantum import simulation_scope
from .randomness import Stream, rng
from .sampling import DiscardRecord, ShotContext, ShotRecord, Stage
from .training import _commit, _read, validation_metrics, validation_pools


@contextmanager
def _writer_lock(shard):
    """Use an OS lock that is released even if the training process stops."""
    shard.mkdir(parents=True, exist_ok=True)
    with (shard / "writer.lock").open("a+b") as file:
        file.seek(0)
        if os_name == "nt":
            import msvcrt

            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise OSError("this evaluation shard already has a writer") from exc
            try:
                yield
            finally:
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(file, fcntl.LOCK_UN)


def _arm(shard, seed, method):
    return shard / "training" / f"seed-{seed}" / method.value


def _test_path(shard, seed):
    return shard / "test-results" / f"seed-{seed}.json"


def _once(path, document):
    if path.exists():
        if _read(path) != document:
            raise ValueError(f"saved {path.name} disagrees with the frozen run")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        _commit(path, document)


def _prepare(plan, config, source):
    policy = plan["split"]
    split = split_wdbc(source, policy["split_seed"])
    data, _ = validation_pools(preprocess(source, split), config, policy["validation_pool_seed"])
    hospitals = partition(data.train, Partition.DIRICHLET, policy["hospital_seed"], config.clients,
                          alpha=config.label_skew_alpha).hospitals
    return split, data, hospitals


def _initial(config, seed):
    return rng(seed, Stream.INITIALIZATION, 0).uniform(-0.5, 0.5, config.angles)


def _records(entries):
    records = []
    for entry in entries:
        row = dict(entry)
        kind = row.pop("kind")
        if kind == "ShotRecord":
            context = dict(row.pop("context"))
            context["stage"] = Stage(context["stage"])
            records.append(ShotRecord(context=ShotContext(**context), **row))
        elif kind == "DiscardRecord":
            records.append(DiscardRecord(**row))
        else:
            raise ValueError("unrecognized checkpoint ledger entry")
    return tuple(records)


def _audit_checkpoint(record, config, seed, method, index, theta, batch_digest):
    row = record["round"]
    budget = config.budget(method)
    if ((row["seed"], row["method"], row["round_index"]) != (seed, method.value, index)
            or row["theta_old"] != theta.tolist() or row["batch_digest"] != batch_digest
            or row["planned_budget"] != asdict(budget) or row["learning_rate"] != config.learning_rate
            or row["measurement_accounting"] != "actual" or row["hypothetical"]):
        raise ValueError("checkpoint identity, batch, budget or theta chain mismatch")
    gradient = np.asarray(row["gradient"])
    new_theta = theta - config.learning_rate * gradient
    if gradient.shape != theta.shape or not np.isfinite(new_theta).all() or new_theta.tolist() != row["theta_new"]:
        raise ValueError("checkpoint has an invalid server update")
    allocation = row["allocation"]
    counts = np.asarray(allocation["shots"])
    if (counts.dtype.kind not in "iu" or counts.shape != (budget.cells,)
            or counts.min() < config.min_production_per_sign or counts.sum() != budget.production
            or allocation["reference"] != list(budget.reference(index))):
        raise ValueError("checkpoint has invalid production counts")
    discarded = set()
    if method == Method.UNIFORM_REFERENCE:
        discarded.update((Stage.VALIDATION_FORWARD, Stage.VALIDATION_SHIFT, Stage.PILOT))
    if method == Method.GUARDED:
        defined = row["direction"]["defined"]
        if defined and allocation["guard"]["passed"] is not True:
            raise ValueError("guard did not certify the recorded schedule")
        if not defined:
            discarded.add(Stage.PILOT)
            if allocation["status"] != "undefined_direction" or allocation["shots"] != allocation["reference"]:
                raise ValueError("invalid undefined-direction checkpoint")
    elif allocation["shots"] != allocation["reference"]:
        raise ValueError("uniform checkpoint has nonuniform allocation")

    ledger = SimpleNamespace(entries=_records(record["ledger"]))
    counts = counts.reshape(config.clients * config.batch_size, config.angles, 2)
    stages = _audit_ledger(ledger, _expected_records(config, budget, counts), discarded, method, index)
    if (stages != row["actual_stage_shots"] or sum(stages.values()) != row["total_shots"]
            or row["total_shots"] != config.shots_per_round
            or row["discarded_shots"] != sum(stages[stage] for stage in discarded)):
        raise ValueError("checkpoint shot ledger does not reconcile")
    return new_theta


def _batch_digests(config, hospitals, seed):
    return [
        canonical_batch_digest(config, hospitals, seed, index)
        for index in range(config.rounds)
    ]


def canonical_batch_digest(config, hospitals, seed, index):
    batches = draw_round_batches(config, hospitals, seed, index)
    # Match the established digest in federated.run_round.
    return sha256(json.dumps([batch.indices.tolist() for batch in batches]).encode()).hexdigest()


def _read_chain(folder, config, seed, method, batches):
    paths = sorted(folder.glob("round-*.json"))
    if len(paths) > config.rounds:
        raise ValueError(f"too many checkpoints in {folder}")
    theta = _initial(config, seed)
    hashes, statuses = {}, Counter()
    shots, discarded, elapsed = 0, 0, 0.
    for index, path in enumerate(paths):
        if path.name != f"round-{index:04d}.json":
            raise ValueError(f"checkpoint sequence has a gap in {folder}")
        record = _read(path)
        theta = _audit_checkpoint(record, config, seed, method, index, theta, batches[index])
        row = record["round"]
        statuses[row["allocation"]["status"]] += 1
        shots += row["total_shots"]
        discarded += row["discarded_shots"]
        elapsed += record["training_seconds"]
        hashes[path.name] = digest(path)
    return theta, hashes, {
        "rounds": len(paths), "shots": shots, "discarded_shots": discarded,
        "statuses": dict(statuses), "training_seconds": elapsed,
    }


def _train(shard, plan, config, data, hospitals, max_new_rounds):
    budget = max_new_rounds
    for seed, method in planned_cells(plan):
        folder = _arm(shard, seed, method)
        batches = _batch_digests(config, hospitals, seed)
        theta, hashes, _ = _read_chain(folder, config, seed, method, batches)
        if len(hashes) == config.rounds:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(len(hashes), config.rounds):
            started = perf_counter()
            measured = run_round(config, data, hospitals, theta, seed, method, round_index=index)
            record = {
                "round": measured.summary, "training_seconds": perf_counter() - started,
                "ledger": [{"kind": type(entry).__name__, **asdict(entry)} for entry in measured.ledger.entries],
            }
            theta = _audit_checkpoint(record, config, seed, method, index, theta, batches[index])
            _commit(folder / f"round-{index:04d}.json", record)
            if budget is not None:
                budget -= 1
                if budget == 0:
                    return
        print(f"seed {seed} {method}: committed {config.rounds} audited rounds", flush=True)


def _training_seal(shard, plan, config, hospitals):
    hashes, models, accounting = {}, {}, {}
    for seed, method in planned_cells(plan):
        folder = _arm(shard, seed, method)
        theta, files, costs = _read_chain(folder, config, seed, method, _batch_digests(config, hospitals, seed))
        if len(files) != config.rounds:
            raise ValueError("every planned training cell must be complete before test unlock")
        models[seed, method] = theta
        accounting[f"{seed}/{method.value}"] = costs
        hashes.update({(folder / name).relative_to(shard).as_posix(): checksum for name, checksum in files.items()})
    return models, {
        "checkpoint_hashes": hashes, "training_sha256": canonical_digest(hashes),
        "run_manifest_sha256": digest(shard / "run-manifest.json"), "accounting": accounting,
    }


def _scores(angles, theta, evaluation_seed, shots, method):
    started = perf_counter()
    contexts = tuple(ShotContext(Stage.FINAL_EVALUATION, method.value, example=i) for i in range(len(angles)))
    with simulation_scope() as scope:
        prediction = scope.sampled.measure(
            angles, theta, shots, rng(evaluation_seed, Stream.FINAL_EVALUATION, 0), contexts=contexts,
        )
        count = scope.sampled.ledger.total_shots
        rows = scope.sampled.ledger.entries
        if (count != len(angles) * shots or scope.stats.measurement_shots != count or scope.stats.diagnostic_settings
                or len(rows) != len(angles)
                or any(row.context != ctx or row.actual_shots != shots for row, ctx in zip(rows, contexts, strict=True))):
            raise RuntimeError("held-out measurement ledger did not match the frozen rule")
    cost = {"shots": count, "exact_settings": 0, "measurement_calls": 1, "seconds": perf_counter() - started}
    return np.asarray(prediction.plus_counts) / shots, cost


def _evaluate_test(shard, plan, source, data, split, models, seal):
    seal_path = shard / "training-seal.json"
    if not seal_path.is_file() or _read(seal_path) != seal:
        raise ValueError("training seal is required and must match before accessing test rows")
    if not np.array_equal(split.test, data.test_indices):
        raise ValueError("test indices do not match the sealed split")
    # No earlier code transforms or scores these held-out examples.
    indices = data.test_indices
    angles = data.transform.transform(source.features[indices])
    labels = source.labels[indices]
    shots = plan["evaluation"]["shots_per_row"]
    for seed in plan["shards"][SHARD]["seeds"]:
        path = _test_path(shard, seed)
        if path.exists():
            continue
        evaluation_seed = plan["evaluation_seeds"][str(seed)]
        identity = {"seed": seed, "evaluation_seed": evaluation_seed, "test_size": len(indices),
                    "training_sha256": seal["training_sha256"], "training_seal_sha256": digest(seal_path)}
        arms = {}
        for method in plan["shards"][SHARD]["methods"]:
            selected = Method(method)
            scores, cost = _scores(angles, models[seed, selected], evaluation_seed, shots, selected)
            arms[method] = {"metrics": validation_metrics(labels, scores), "evaluation_cost": cost}
        path.parent.mkdir(parents=True, exist_ok=True)
        _commit(path, {**identity, "arms": arms})
        print(f"seed {seed}: committed held-out aggregates for all paired methods", flush=True)


def paired_interval(differences):
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("paired intervals require at least two finite seed differences")
    mean = float(values.mean())
    half = float(t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean_difference": mean, "ci95": [mean - half, mean + half],
            "positive": int(np.sum(values > 0)), "negative": int(np.sum(values < 0)),
            "ties": int(np.sum(values == 0)), "pairs": len(values)}


def _failure_records(shard):
    return [_read(path) for path in sorted((shard / "failures").glob("*.json"))]


def _report(shard, plan, seal):
    seeds = plan["shards"][SHARD]["seeds"]
    methods = plan["shards"][SHARD]["methods"]
    results = {seed: _read(_test_path(shard, seed)) for seed in seeds}
    if set((shard / "test-results").glob("seed-*.json")) != {_test_path(shard, seed) for seed in seeds}:
        raise ValueError("expected exactly the frozen seeds' held-out results")
    test_size = _read(shard / "run-manifest.json")["split_sizes"]["test"]
    evaluation_shots = 0
    for seed, row in results.items():
        if (row["seed"] != seed or row["evaluation_seed"] != plan["evaluation_seeds"][str(seed)]
                or row["training_sha256"] != seal["training_sha256"]
                or row["training_seal_sha256"] != digest(shard / "training-seal.json")
                or row["test_size"] != test_size or set(row["arms"]) != set(methods)):
            raise ValueError("held-out result identity or training seal mismatch")
        for arm in row["arms"].values():
            cost = arm["evaluation_cost"]
            if cost["shots"] != test_size * plan["evaluation"]["shots_per_row"] or cost["exact_settings"] != 0:
                raise ValueError("held-out evaluation budget mismatch")
            evaluation_shots += cost["shots"]
    paired = {}
    for baseline in (PRIMARY_BASELINE, Method.UNIFORM_REFERENCE):
        by_seed = {}
        for seed, row in results.items():
            arms = row["arms"]
            by_seed[seed] = {k: arms[Method.GUARDED]["metrics"][k] - arms[baseline]["metrics"][k] for k in METRICS}
        paired[baseline] = {
            "by_seed": by_seed,
            "intervals": {k: paired_interval([d[k] for d in by_seed.values()]) for k in METRICS},
        }
    stats = list(seal["accounting"].values())
    guard = [row for key, row in seal["accounting"].items() if key.endswith("/" + Method.GUARDED)]
    statuses = Counter()
    for row in guard:
        statuses.update(row["statuses"])
    return {
        "status": "complete", "shard": SHARD, "pending_shards": [],
        "planned_cells": len(seeds) * len(methods), "completed_cells": len(seeds) * len(methods),
        "failed_cells": [], "skipped_cells": [],
        "excluded_methods": plan["selection_rules"]["exclusions"], "test_size": test_size,
        "training_rounds": sum(s["rounds"] for s in stats), "training_shots": sum(s["shots"] for s in stats),
        "discarded_training_shots": sum(s["discarded_shots"] for s in stats), "guard_statuses": dict(statuses),
        "training_seconds": sum(s["training_seconds"] for s in stats), "evaluation_shots": evaluation_shots,
        "evaluation_seconds": sum(a["evaluation_cost"]["seconds"] for row in results.values() for a in row["arms"].values()),
        "evaluation_exact_settings": 0,
        "test_means": {method: {k: float(np.mean([row["arms"][method]["metrics"][k] for row in results.values()]))
                                for k in METRICS} for method in methods},
        "paired_guarded_minus_baseline": paired,
    }


def _verify_training_files(shard, seal):
    hashes = seal["checkpoint_hashes"]
    actual = {p.relative_to(shard).as_posix() for p in (shard / "training").glob("seed-*/*/round-*.json")}
    if (actual != set(hashes) or canonical_digest(hashes) != seal["training_sha256"]
            or digest(shard / "run-manifest.json") != seal["run_manifest_sha256"]
            or any(digest(shard / name) != checksum for name, checksum in hashes.items())):
        raise ValueError("sealed training artifacts changed")


def status_panel(panel: Path):
    plan = load_protocol(panel)
    shard = panel / SHARD
    lock = shard / "completion-lock.json"
    if lock.exists():
        completed = _read(lock)
        files = {"summary.json", "run-manifest.json", "training-seal.json"}
        files.update(_test_path(shard, seed).relative_to(shard).as_posix()
                     for seed in plan["shards"][SHARD]["seeds"])
        hashes = completed["shard_file_hashes"]
        if (set(hashes) != files or digest(panel / "protocol.json") != completed["protocol_sha256"] or any(
            digest(shard / name) != checksum for name, checksum in hashes.items()
        )):
            raise ValueError("locked evaluation artifacts changed")
        _verify_training_files(shard, _read(shard / "training-seal.json"))
        return {**_read(shard / "summary.json"), "recorded_failed_attempts": completed["recorded_failed_attempts"]}
    config = plan_config(plan)
    cells = planned_cells(plan)
    count = [len(list(_arm(shard, seed, method).glob("round-*.json"))) for seed, method in cells]
    return {
        "status": "pending", "shard": SHARD, "pending_shards": [SHARD],
        "planned_cells": len(cells), "trained_cells": sum(n == config.rounds for n in count),
        "recorded_training_rounds": sum(count), "training_sealed": (shard / "training-seal.json").exists(),
        "recorded_test_seeds": sum(_test_path(shard, seed).exists() for seed in config.seeds),
        "recorded_failed_attempts": _failure_records(shard),
    }


def run_panel(panel: Path, *, shard_name: str, max_new_rounds=None, train_only=False):
    if shard_name != SHARD or (max_new_rounds is not None and max_new_rounds < 1):
        raise ValueError("select the frozen primary shard and a positive round limit")
    plan = load_protocol(panel, verify_environment=True)
    shard = panel / shard_name
    with _writer_lock(shard):
        if (shard / "completion-lock.json").exists():
            return status_panel(panel)
        action = "prepare"
        try:
            config = plan_config(plan)
            if not (shard / "training-seal.json").exists():
                needed = _read(panel / "preflight.json")["estimated_storage_with_margin_bytes"]
                if disk_usage(panel).free < needed:
                    raise OSError("insufficient free disk for the frozen panel")
            source = load_wdbc()
            split, data, hospitals = _prepare(plan, config, source)
            _once(shard / "run-manifest.json", {
                "panel_id": panel.name, "shard": SHARD, "protocol_sha256": digest(panel / "protocol.json"),
                "split_sizes": {key: len(value) for key, value in asdict(split).items()},
                "split_digests": {key: canonical_digest(value.tolist()) for key, value in asdict(split).items()},
                "training_site_sizes": [len(site.rows.labels) for site in hospitals],
                "planned_cells": [{"training_seed": seed, "method": method,
                                   "evaluation_seed": plan["evaluation_seeds"][str(seed)]}
                                  for seed, method in planned_cells(plan)],
                "deduplication": {k: len(source.audit[k]) for k in ("excluded_repeats", "excluded_conflicting_groups")},
            })
            seal_path = shard / "training-seal.json"
            if not seal_path.exists():
                action = "train"
                _train(shard, plan, config, data, hospitals, max_new_rounds)
                coverage = status_panel(panel)
                if coverage["trained_cells"] != coverage["planned_cells"]:
                    return coverage
            action = "seal_training"
            models, seal = _training_seal(shard, plan, config, hospitals)
            _once(seal_path, seal)
            if train_only:
                return status_panel(panel)
            action = "evaluate"
            _evaluate_test(shard, plan, source, data, split, models, seal)
            action = "finalize"
            report = _report(shard, plan, seal)
            _once(shard / "summary.json", report)
            files = [shard / n for n in ("summary.json", "run-manifest.json", "training-seal.json")]
            files.extend(_test_path(shard, seed) for seed in config.seeds)
            _commit(shard / "completion-lock.json", {
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "protocol_sha256": digest(panel / "protocol.json"),
                "shard_file_hashes": {p.relative_to(shard).as_posix(): digest(p) for p in files},
                "recorded_failed_attempts": _failure_records(shard),
            })
            return status_panel(panel)
        except Exception as exc:
            failures = shard / "failures"
            failures.mkdir(exist_ok=True)
            _commit(failures / f"{time_ns()}.json", {"stage": action, "type": type(exc).__name__})
            raise
