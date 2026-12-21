"""Exact enumeration and count-based direction/interval diagnostics."""

import csv
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.stats import binom

from .config import Method, RunConfig
from .data import load_wdbc, preprocess, split_wdbc
from .gradients import sample_forward, sample_shifts
from .intervals import (IntervalMethod, empirical_bernstein_radius, failure_probability,
                        pauli_variance_interval, probability_interval)
from .partitions import Partition, partition
from .protection import normalize_direction, sample_protected_direction, summarize_pilots
from .quantum import simulation_scope
from .randomness import Stream, rng
from .runs import code_version, reserve_folder
from .sampling import ShotContext, ShotLedger, Stage, _draw_pauli


COVERAGE_GRID = np.array([0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1])
COVERAGE_TOLERANCE = 1e-12


def enumeration_report() -> list[dict]:
    """Sum all Binomial(m,q) masses, with no Monte Carlo coverage estimate."""
    records = []
    for method in IntervalMethod:
        for m in (1, 2, 3, 5, 8, 10, 20):
            if method == IntervalMethod.EMPIRICAL_BERNSTEIN and m < 2:
                continue
            for delta in (0.05, 0.05 / 48):
                k = np.arange(m + 1)
                probability = probability_interval(k, m, delta, method=method)
                variance = pauli_variance_interval(probability)
                mass = binom.pmf(k[:, None], m, COVERAGE_GRID)
                covered = ((probability.lower[:, None] <= COVERAGE_GRID)
                           & (probability.upper[:, None] >= COVERAGE_GRID))
                target = 4 * COVERAGE_GRID * (1 - COVERAGE_GRID)
                variance_covered = ((variance.lower[:, None] <= target)
                                    & (variance.upper[:, None] >= target))
                q_coverage = np.sum(mass * covered, axis=0)
                v_coverage = np.sum(mass * variance_covered, axis=0)
                records.append({
                    "method": method.value, "m": m, "cell_delta": delta,
                    "minimum_probability_coverage": float(q_coverage.min()),
                    "minimum_variance_coverage": float(v_coverage.min()),
                    "passed": bool(np.all(q_coverage >= 1 - delta - COVERAGE_TOLERANCE)
                                   and np.all(v_coverage >= 1 - delta - COVERAGE_TOLERANCE)),
                })
    return records


def _width_table(seed, repeats, delta, ledger):
    # Forty-eight fixed synthetic cells. Both methods see identical measured counts.
    q = np.linspace(0.01, 0.99, 48)
    contexts = tuple(ShotContext(Stage.PILOT, "interval_widths", client=i // 16,
                                 angle=(i % 16) // 2, sign=1 if i % 2 == 0 else -1)
                     for i in range(48))
    rows = []
    for m in (8, 16, 32, 100, 1000):
        counts = _draw_pauli(q, m, rng(seed, Stream.PILOTS, 4, m), ledger,
                             contexts, repetitions=repeats)
        row = {"pilot_shots_per_cell": m}
        for method in IntervalMethod:
            probability = probability_interval(counts.plus_counts, counts.shots, delta / len(q),
                                               method=method)
            variance = pauli_variance_interval(probability)
            row[method.value + "_median_probability_width"] = float(np.median(probability.width))
            row[method.value + "_median_variance_width"] = float(np.median(variance.width))
        rows.append(row)
    return rows


def save_protection_report(config: RunConfig, root: Path, *, round_delta: float = 0.05,
                           width_repeats: int = 1000) -> Path:
    round_delta = failure_probability(round_delta)
    if type(width_repeats) is not int or width_repeats < 2:
        raise ValueError("width_repeats must be an integer >= 2")
    if config.qubits != 4 or config.angles != 8:
        raise ValueError("the implemented circuit requires four qubits and eight angles")
    source = load_wdbc()
    experiments, payloads, ledgers = [], {}, []
    for seed in config.seeds:
        prepared = preprocess(source, split_wdbc(source, seed))
        allocation = partition(prepared.train, Partition.DIRICHLET, seed, config.clients,
                               alpha=config.label_skew_alpha)
        x, y, client = [], [], []
        for i, site in enumerate(allocation.hospitals):
            chosen = rng(seed, Stream.BATCHES, 0, i).choice(
                len(site.rows.labels), config.batch_size, replace=False
            )
            x.append(site.rows.angles[chosen])
            y.append(site.rows.labels[chosen])
            client.extend([i] * config.batch_size)
        x, y = np.concatenate(x), np.concatenate(y)
        theta = rng(seed, Stream.INITIALIZATION, 0).uniform(-0.5, 0.5, 8)
        with simulation_scope() as scope:
            direction = sample_protected_direction(
                scope.sampled, prepared, theta, seed, method="protection_check",
                examples=config.proxy_examples, forward_shots=config.proxy_forward_shots,
                shift_shots=config.proxy_shots_per_sign, threshold=config.direction_threshold,
            )
            residual = sample_forward(scope.sampled, x, theta, y, config.forward_shots, client, seed,
                                      method="protection_check")
            pilots = sample_shifts(scope.sampled, x, theta, config.pilot_shots_per_sign, client, seed,
                                   method="protection_check", stage=Stage.PILOT)
            summaries = {
                method.value: summarize_pilots(
                    residual, pilots, client, [h.weight for h in allocation.hospitals], direction,
                    round_delta=round_delta, method=method,
                ) for method in IntervalMethod
            }
            reference = np.array(config.budget(Method.GUARDED).reference(0)).reshape(len(x), 8, 2)
            # Fixed reference measurements exercise accounting. No allocator or update is run.
            sample_shifts(scope.sampled, x, theta, reference, client, seed, method="protection_check")
            actual = scope.sampled.ledger.summary()
            measured_direction = sum(actual["stage_shots"].get(stage.value, 0)
                                     for stage in (Stage.VALIDATION_FORWARD, Stage.VALIDATION_SHIFT))
            passed = (direction.measured_shots == measured_direction
                      and actual["total_shots"] == config.shots_per_round
                      and scope.stats.diagnostic_settings == 0
                      and all(s.family_size == len(x) * 16 for s in summaries.values()))
            experiments.append({
                "seed": seed, "direction_defined": direction.defined, "direction_norm": direction.norm,
                "direction_unit": None if direction.unit is None else direction.unit.tolist(),
                "fallback_reason": direction.fallback_reason,
                "direction_measured_shots": direction.measured_shots,
                "ledger": actual, "simulator_stats": asdict(scope.stats), "passed": passed,
            })
            payloads[f"seed-{seed}-pilots.json"] = {method: summary.to_dict()
                                                   for method, summary in summaries.items()}
            ledgers.append((f"seed-{seed}-shots.jsonl", scope.sampled.ledger))

    coverage = enumeration_report()
    width_ledger = ShotLedger()
    widths = _width_table(config.seeds[0], width_repeats, round_delta, width_ledger)
    fixture_q = probability_interval(95, 100, 0.05, method=IntervalMethod.EMPIRICAL_BERNSTEIN)
    fixture_v = pauli_variance_interval(fixture_q)
    fixture = {"radius": float(empirical_bernstein_radius(95, 100, 0.05)),
               "variance_lower": float(fixture_v.lower), "variance_upper": float(fixture_v.upper)}
    known = normalize_direction([0.3, 0.4, 0, 0, 0, 0, 0, 0])
    zero = normalize_direction(np.zeros(8))
    passed = (
        all(row["passed"] for row in coverage) and all(e["passed"] for e in experiments)
        and abs(fixture["radius"] - 0.336252) < 1e-6
        and abs(fixture["variance_upper"] - 0.682188) < 1e-6
        and fixture["variance_lower"] == 0 and not zero.defined
        and np.allclose(known.unit[:2], [0.6, 0.8])
    )
    report = {
        "status": "passed" if passed else "failed", "round_delta": round_delta,
        "coverage_q_grid": COVERAGE_GRID.tolist(), "coverage_numeric_tolerance": COVERAGE_TOLERANCE,
        "coverage": coverage, "fixture_95_of_100": fixture, "experiments": experiments,
        "width_repeats": width_repeats, "width_true_q": np.linspace(0.01, 0.99, 48).tolist(),
        "width_cell_delta": round_delta / 48, "width_table": widths,
        "width_ledger": width_ledger.summary(),
    }
    identity = {"method": "protection_check", "config": asdict(config), "round_delta": round_delta,
                "width_repeats": width_repeats, "code_version": code_version()}
    folder = reserve_folder(root, identity)
    manifest = {**identity, "run_id": folder.name, "interpreter": sys.executable,
                "python": sys.version, "platform": platform.platform(),
                "numpy": np.__version__, "scipy": scipy.__version__}
    for name, payload in {"manifest.json": manifest, "summary.json": report, **payloads}.items():
        with (folder / name).open("x", encoding="utf-8") as file:
            json.dump(payload, file, sort_keys=True, indent=2, allow_nan=False)
            file.write("\n")
    for name, ledger in ledgers:
        ledger.save(folder / name)
    width_ledger.save(folder / "width-shots.jsonl")
    with (folder / "widths.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(widths[0]))
        writer.writeheader()
        writer.writerows(widths)
    print(f"Protection checks {report['status']}, {len(coverage)} coverage cases, "
          f"{len(experiments)} seed diagnostics -> {folder}")
    if not passed:
        raise ValueError(f"protection checks failed; evidence saved at {folder}")
    return folder

