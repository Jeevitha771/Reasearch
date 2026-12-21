"""Frozen-state audit of the Gamma guard and the existing full-box allocator."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from enum import StrEnum
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .config import Method, RunConfig
from .data import load_wdbc, preprocess, split_wdbc
from .federated import _audit_ledger, _discard_stage, _expected_records, draw_round_batches
from .fixed_states import reference_states
from .gamma import allocate_gamma_summary, gamma_change
from .gradients import sample_forward, sample_shifts
from .intervals import IntervalMethod
from .partitions import Partition, partition
from .protection import sample_protected_direction, summarize_pilots
from .quantum import simulation_scope
from .runs import code_version, reserve_folder
from .sampling import Stage
from .scheduler import allocate_summary, guard_tolerance, robust_change
from .training import _commit


class AuditMethod(StrEnum):
    GAMMA = "gamma_guard"


CHECKPOINTS = (0, 2)
REPEATS = 6
PILOT_COUNTS = (4, 8, 16)
GAMMA_FRACTIONS = (.25, .5, 1.)
INTERVALS = (IntervalMethod.CLOPPER_PEARSON, IntervalMethod.EMPIRICAL_BERNSTEIN)


def _measure(config, sampled, data, batch, theta, seed, index, repeat, interval, fraction):
    x, labels, client, weights = batch
    method = Method.GUARDED if fraction is None else AuditMethod.GAMMA
    budget = config.budget(Method.GUARDED)
    reference = np.asarray(budget.reference(index))
    context = dict(method=method.value, round_index=index, replicate=repeat)
    residual = sample_forward(sampled, x, theta, labels, config.forward_shots, client, seed, **context)
    direction = sample_protected_direction(
        sampled, data, theta, seed, **context, examples=config.proxy_examples,
        forward_shots=config.proxy_forward_shots, shift_shots=config.proxy_shots_per_sign,
        threshold=config.direction_threshold,
    )
    pilots = sample_shifts(sampled, x, theta, config.pilot_shots_per_sign, client, seed,
                           **context, stage=Stage.PILOT)
    summary = summarize_pilots(residual, pilots, client, weights, direction, method=interval)
    discarded = set()
    if not direction.defined:
        _discard_stage(sampled.ledger, Stage.PILOT, "pilot counts unused by allocation")
        discarded.add(Stage.PILOT)
    options = dict(reference=reference, minimum=config.min_production_per_sign)
    if fraction is None:
        result = allocate_summary(summary, budget.production, **options)
        score = result.worst_change
    else:
        result = allocate_gamma_summary(summary, budget.production, gamma=fraction * budget.cells, **options)
        score = result.gamma_score
    shots = result.shots
    counts = shots.reshape(len(x), config.angles, 2)
    if (shots.dtype.kind not in "iu" or sum(map(int, shots)) != budget.production
            or np.any(shots < config.min_production_per_sign)):
        raise RuntimeError("invalid production allocation")
    # Audit the chosen schedule before requesting independent production shots.
    box_score = None
    if direction.defined:
        box_score = robust_change(shots, reference, summary.L, summary.U)
        tolerance = guard_tolerance(reference, summary.U)
        scale = float(np.sum(summary.U / reference))
        checked = box_score if fraction is None else gamma_change(
            shots, reference, summary.L, summary.U, fraction * budget.cells,
        )
        if abs(checked - score) > 1e-13 * scale or checked > tolerance:
            raise RuntimeError("rounded schedule failed its robust-score check")
        if fraction == 1. and abs(checked - box_score) > 1e-13 * scale:
            raise RuntimeError("Gamma=H and box disagree on the same schedule")
    estimate = sample_shifts(sampled, x, theta, counts, client, seed, **context)
    if not np.array_equal(counts, estimate.measurements.shots):
        raise RuntimeError("production did not follow the audited schedule")
    stages = _audit_ledger(sampled.ledger, _expected_records(config, budget, counts), discarded, method, index)
    if sum(stages.values()) != sampled.ledger.total_shots or sampled.ledger.total_shots != config.shots_per_round:
        raise RuntimeError("shot ledger total differs from the configured budget")

    row = {
        "seed": seed, "checkpoint": index, "replicate": repeat,
        "method": method, "interval": interval, "gamma_fraction": fraction,
        "pilot_shots_per_sign": config.pilot_shots_per_sign,
        "actual_stage_shots": stages, "total_shots": sampled.ledger.total_shots,
        "discarded_shots": budget.pilots if discarded else 0,
        "production_counts": shots.tolist(), "matched_reference_counts": reference.tolist(),
        "status": result.status, "reason": result.reason, "solver_status": result.solver_status, "dcp": result.dcp,
        "uniform_returned": bool(np.array_equal(shots, reference)),
        "estimated_trace_change": result.trace - result.reference_trace,
        "gamma_score": score if fraction is not None else None, "full_box_score": box_score,
    }
    return row, residual, direction, summary


def _measure_state(config, data, hospitals, theta, seed, index):
    batches = draw_round_batches(config, hospitals, seed, index)
    x = np.concatenate([part.angles for part in batches])
    labels = np.concatenate([part.labels for part in batches])
    client = np.repeat(np.arange(config.clients), config.batch_size)
    weights = np.array([len(site.rows.labels) for site in hospitals])
    weights = weights / weights.sum()
    batch = x, labels, client, weights
    decisions = []
    with simulation_scope() as scope:
        for repeat in range(REPEATS):
            common = None
            for count in PILOT_COUNTS:
                setting = replace(config, pilot_shots_per_sign=count)
                matched_pilot = None
                for interval, fraction in product(INTERVALS, (None, *GAMMA_FRACTIONS)):
                    record = _measure(setting, scope.new_sampler(), data, batch, theta,
                                      seed, index, repeat, interval, fraction)
                    _, residual, direction, summary = record
                    forward_and_direction = (residual.forward.plus_counts.tolist(),
                                             None if direction.unit is None else direction.unit.tolist())
                    if common is None:
                        common = forward_and_direction
                    if forward_and_direction != common:
                        raise RuntimeError("forward or direction draw differs across paired methods")
                    if matched_pilot is None:
                        matched_pilot = summary.positive_counts
                    if not np.array_equal(matched_pilot, summary.positive_counts):
                        raise RuntimeError("pilot counts differ within a pilot level")
                    decisions.append(record)
        if (scope.stats.diagnostic_settings or scope.stats.measurement_shots
                != sum(row["total_shots"] for row, *_ in decisions)):
            raise RuntimeError("measurement accounting or exact-diagnostic boundary failed")
    return x, decisions


def _audit_state(theta, x, decisions):
    started = perf_counter()
    with simulation_scope() as offline:
        shifted = offline.exact.shifted(x, theta)
        exact_settings = offline.stats.diagnostic_settings
    elapsed = perf_counter() - started
    rows = []
    for row, _, direction, summary in decisions:
        if direction.defined:
            scale = summary.gradient_scale_squared
            coordinate = np.tile(np.repeat(direction.unit**2, 2), len(x))
            trace_coeff = (1 - shifted.ravel()**2) * scale
            w = trace_coeff * coordinate
            shots = np.asarray(row["production_counts"])
            reference = np.asarray(row["matched_reference_counts"])
            change = 1 / shots - 1 / reference
            tolerance = guard_tolerance(reference, summary.U)
            slack = 64 * np.finfo(float).eps * np.maximum(w, summary.U)
            covered = bool(np.all((w >= summary.L - slack) & (w <= summary.U + slack)))
            actual = float(w @ change)
            box_score = row["full_box_score"]
            audit_tolerance = tolerance + float(np.sum(slack / reference))
            violated = actual > audit_tolerance
            if (covered and actual > box_score + audit_tolerance
                    or covered and violated and row["gamma_fraction"] in (None, 1.)):
                raise RuntimeError("covered actual variance violated its full-box bound")
            row.update(
                true_directional_change=actual, true_trace_change=float(trace_coeff @ change),
                directional_violation=violated, covered_by_full_box=covered,
                mean_width=float(np.mean(summary.U - summary.L)),
                full_box_score_positive=box_score > tolerance,
            )
        else:
            row.update(true_directional_change=None, true_trace_change=None, directional_violation=None,
                       covered_by_full_box=None, mean_width=None, full_box_score_positive=None)
        rows.append(row)
    return rows, exact_settings, elapsed


def _summaries(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["pilot_shots_per_sign"], row["interval"], row["gamma_fraction"])].append(row)

    def mean(data, key):
        return float(np.mean([row[key] for row in data])) if data else None

    summaries = []
    for (pilot, interval, fraction), group in grouped.items():
        defined = [row for row in group if row["directional_violation"] is not None]
        covered = [row for row in defined if row["covered_by_full_box"]]
        directions = [row["true_directional_change"] for row in defined]
        stages = group[0]["actual_stage_shots"]
        summaries.append(dict(
            pilot_shots_per_sign=pilot, interval=interval, gamma_fraction=fraction, decisions=len(group),
            direction_defined=len(defined), statuses=Counter(row["status"] for row in group),
            uniform_returned=sum(row["uniform_returned"] for row in group),
            uniform_returned_fraction=sum(row["uniform_returned"] for row in group) / len(group),
            uniform_only_proven=sum(row["status"] == "forced_uniform" for row in group),
            true_directional_violations=sum(row["directional_violation"] for row in defined),
            true_violation_fraction=(sum(row["directional_violation"] for row in defined)
                                     / len(defined) if defined else None),
            max_true_directional_change=max(directions, default=None),
            covered_full_box=len(covered),
            true_violations_when_box_covered=sum(row["directional_violation"] for row in covered),
            positive_full_box_scores=sum(row["full_box_score_positive"] for row in defined),
            mean_estimated_trace_change=mean(group, "estimated_trace_change"),
            mean_true_trace_change=mean(defined, "true_trace_change"),
            mean_protected_interval_width=mean(defined, "mean_width"),
            shots_per_round=stages,
            pilot_fraction=stages["pilot"] / sum(stages.values()),
        ))
    return summaries


def save_gamma_audit(config: RunConfig, root: Path) -> Path:
    if config.rounds <= max(CHECKPOINTS):
        raise ValueError("gamma-audit needs at least three configured rounds")
    identity = {
        "experiment": "gamma_frozen_audit", "config": asdict(config), "checkpoints": CHECKPOINTS,
        "repeats": REPEATS, "pilot_counts_per_sign": PILOT_COUNTS, "intervals": INTERVALS,
        "gamma_fractions": GAMMA_FRACTIONS, "round_delta": 0.05, "partition": Partition.DIRICHLET,
        "code_version": code_version(),
    }
    output = reserve_folder(root, identity)
    _commit(output / "manifest.json", {
        **identity, "run_id": output.name,
        "versions": {pkg: version(pkg) for pkg in ("numpy", "scipy", "pennylane", "cvxpy", "clarabel")},
        "comparison": "paired against matched production uniform within each pilot level",
        "scope": "simulated fixed states and validation directions, no training comparison",
    })

    source = load_wdbc()
    rows, trajectory_shots, exact_settings, exact_seconds = [], 0, 0, 0.
    with (output / "decisions.jsonl").open("x", encoding="utf-8") as file:
        for seed in config.seeds:
            data = preprocess(source, split_wdbc(source, seed))
            hospitals = partition(data.train, Partition.DIRICHLET, seed, config.clients,
                                  alpha=config.label_skew_alpha).hospitals
            states, costs = reference_states(config, data, hospitals, seed, CHECKPOINTS)
            trajectory_shots += sum(costs)
            for index, theta in states.items():
                x, decisions = _measure_state(config, data, hospitals, theta, seed, index)
                state_rows, settings, seconds = _audit_state(theta, x, decisions)
                exact_settings += settings
                exact_seconds += seconds
                for row in state_rows:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                file.flush()
                rows.extend(state_rows)
                print(f"seed {seed}, checkpoint {index}: checked {len(state_rows)} schedules", flush=True)
    summaries = _summaries(rows)
    count = len(config.seeds) * len(CHECKPOINTS) * REPEATS
    if len(summaries) != 24 or any(row["decisions"] != count for row in summaries):
        raise RuntimeError("incomplete audit grid")
    _commit(output / "summary.json", {
        "status": "passed", "decisions": len(rows), "conditions": summaries,
        "measured_shots": sum(row["total_shots"] for row in rows), "trajectory_shots": trajectory_shots,
        "offline_exact_settings": exact_settings, "offline_exact_seconds": exact_seconds,
    })
    return output
