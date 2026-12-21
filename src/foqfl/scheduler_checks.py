"""Constructed scheduler fixtures, exhaustive comparisons and timing."""

from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import platform
import sys

import cvxpy as cp
import numpy as np

from .config import validate_seed
from .gradients import SharedResidual, ShiftSamples
from .protection import normalize_direction, summarize_pilots
from .randomness import Stream, rng
from .runs import code_version, reserve_folder
from .sampling import ShotEstimate, Stage
from .scheduler import (AllocationStatus, InfeasibleInput, allocate, allocate_summary,
                        guard_tolerance, robust_change, trace_objective, uniform_reference)


def integer_schedules(total, cells, minimum=2, maximum=None):
    caps = np.full(cells, total) if maximum is None else np.broadcast_to(maximum, (cells,))

    def visit(prefix, left):
        i = len(prefix)
        if i == cells - 1:
            if minimum <= left <= caps[i]:
                yield np.array([*prefix, left], dtype=np.int64)
            return
        high = min(int(caps[i]), left - minimum * (cells - i - 1))
        for value in range(minimum, high + 1):
            yield from visit([*prefix, value], left - value)

    yield from visit([], total)


def exhaustive_case(v, total, lower, upper, *, maximum=None):
    reference = uniform_reference(total, len(v), maximum=maximum)
    tolerance = guard_tolerance(reference, upper)
    # Independent maximization over all endpoints of a small box.
    corners = np.array(list(product(*zip(lower, upper))))
    best, objective, feasible = None, np.inf, 0
    for candidate in integer_schedules(total, len(v), maximum=maximum):
        d = 1 / candidate - 1 / reference
        if float(np.max(corners @ d)) <= tolerance:
            feasible += 1
            value = trace_objective(v, candidate)
            if value < objective:
                best, objective = candidate, value
    result = allocate(v, total, lower=lower, upper=upper, maximum=maximum)
    integer_gap = result.trace - objective
    tolerance_objective = 1e-8 * max(1.0, objective)
    passed = (
        best is not None and result.worst_change <= result.guard_tolerance
        and sum(map(int, result.shots)) == total
        and result.trace <= result.reference_trace * (1 + 1e-10)
        and integer_gap >= -tolerance_objective
        and result.lower_bound <= objective + tolerance_objective
        and (result.continuous_objective is None
             or result.continuous_objective <= objective + tolerance_objective)
    )
    return {
        "v": list(map(float, v)), "L": list(map(float, lower)), "U": list(map(float, upper)),
        "total": total, "maximum": None if maximum is None else np.broadcast_to(maximum, (len(v),)).tolist(),
        "reference": reference.tolist(), "exhaustive_shots": best.tolist(),
        "exhaustive_trace": objective, "feasible_integer_schedules": feasible,
        "integer_rounding_gap": integer_gap, "allocation": result.to_dict(), "passed": bool(passed),
    }


def _sampled_comparisons(seed):
    random = rng(seed, Stream.PILOTS, 5, 1)
    lower, upper = np.array([0.2, 0.7, 1.6]), np.array([0.23, 0.74, 1.65])
    reference = uniform_reference(30, 3)
    tolerance = guard_tolerance(reference, upper)
    passed, checked, maximum_excess = True, 0, -np.inf
    for _ in range(300):
        shots = random.multinomial(24, [1 / 3] * 3) + 2
        value = robust_change(shots, reference, lower, upper)
        corners = np.array(list(product(*zip(lower, upper))))
        if not np.isclose(value, np.max(corners @ (1 / shots - 1 / reference)), rtol=0, atol=1e-14):
            passed = False
        if value <= tolerance:
            checked += 1
            w = random.uniform(lower, upper, (100, 3))
            changes = np.sum(w / shots - w / reference, axis=1)
            maximum_excess = max(maximum_excess, float(changes.max()))
            passed = passed and bool(np.all(changes <= tolerance + 1e-14))
    return {"passed": bool(passed and checked > 0), "candidates": 300, "passing_candidates": checked,
            "coefficient_samples_per_passing_candidate": 100,
            "maximum_sampled_change": maximum_excess, "guard_tolerance": tolerance}


def _pilot_summary(seed):
    forward_random = rng(seed, Stream.TRAIN_FORWARD, 5)
    pilot_random = rng(seed, Stream.PILOTS, 5, 2)
    forward = ShotEstimate(forward_random.binomial(32, [0.25, 0.5, 0.75]), 32)
    residual = SharedResidual(forward, [1, -1, 1])
    counts = pilot_random.binomial(8, np.linspace(0.05, 0.95, 48).reshape(3, 8, 2))
    pilot = ShiftSamples(ShotEstimate(counts, 8), Stage.PILOT)
    return summarize_pilots(residual, pilot, [0, 1, 2], [0.2, 0.3, 0.5],
                            normalize_direction(np.arange(1, 9, dtype=float)))


def save_scheduler_report(root: Path, seed=11, cases=12, repeats=5) -> Path:
    validate_seed(seed)
    if type(cases) is not int or cases < 1 or type(repeats) is not int or repeats < 1:
        raise ValueError("cases and repeats must be positive integers")
    random = rng(seed, Stream.PILOTS, 5, 0)
    comparisons = [exhaustive_case([4, 16, 1], 120, [0, 0, 1], [0, 0, 1])]
    for _ in range(cases):
        cells = int(random.integers(2, 5))
        total = int(random.integers(2 * cells, 6 * cells + 1))
        v = random.uniform(0, 5, cells)
        lower = random.uniform(0, 1, cells)
        upper = lower + random.uniform(0, 0.5, cells)
        comparisons.append(exhaustive_case(v, total, lower, upper, maximum=total))
    fixtures = {
        "rejected_change": robust_change([25, 75], [50, 50], [0.05, 0.60], [0.85, 0.95]),
        "accepted_change": robust_change([40, 60], [50, 50], [0.05, 0.60], [0.25, 0.95]),
        "forced_uniform": allocate([1, 9], 100, lower=[0.1, 0.3], upper=[0.5, 0.8]).to_dict(),
        "zero_guard": allocate([1, 9], 100, lower=[0, 0], upper=[0, 0]).to_dict(),
        "disjoint_constant_trace": allocate([1, 1], 100, lower=[0.1, 0.7], upper=[0.1, 0.7]).to_dict(),
        "rounding_fallback": allocate([2, 1], 5, lower=[0, 1], upper=[0, 1]).to_dict(),
        "undefined_direction": allocate([1, 9], 100, direction_defined=False).to_dict(),
        "tight_budget": allocate([1, 4, 9], 6, lower=[0, 0, 1], upper=[0, 0, 1]).to_dict(),
        "caps": allocate([0, 9, 0], 10, maximum=[3, 3, 8], mode="sqrt").to_dict(),
        "solver_failure": allocate([4, 16, 1], 120, lower=[0, 0, 1], upper=[0, 0, 1],
                                   solver="UNAVAILABLE_TEST_SOLVER").to_dict(),
    }
    try:
        allocate([1, 2], 3, lower=[0, 0], upper=[0, 0])
    except InfeasibleInput as exc:
        fixtures["infeasible_input"] = {"status": exc.status, "reason": str(exc)}
    summary = _pilot_summary(seed)
    benchmark = [allocate_summary(summary, 1392).to_dict() for _ in range(repeats)]
    sampled = _sampled_comparisons(seed)
    passed = (
        all(case["passed"] for case in comparisons) and sampled["passed"]
        and abs(fixtures["rejected_change"] - 0.013) < 1e-14
        and abs(fixtures["accepted_change"] + 0.00075) < 1e-14
        and fixtures["forced_uniform"]["status"] == AllocationStatus.FORCED_UNIFORM
        and fixtures["zero_guard"]["shots"] == [25, 75]
        and fixtures["disjoint_constant_trace"]["status"] == AllocationStatus.OPTIMUM_AT_REFERENCE
        and fixtures["rounding_fallback"]["status"] == AllocationStatus.ROUNDING_FALLBACK
        and fixtures["undefined_direction"]["status"] == AllocationStatus.UNDEFINED_DIRECTION
        and fixtures["solver_failure"]["status"] == AllocationStatus.NUMERICAL_FALLBACK
        and fixtures.get("infeasible_input", {}).get("status") == "infeasible_input"
        and all(sum(b["shots"]) == 1392 and min(b["shots"]) >= 2
                and b["worst_change"] <= b["guard_tolerance"]
                and b["trace"] <= b["reference_trace"] * (1 + 1e-10) for b in benchmark)
    )
    report = {
        "status": "passed" if passed else "failed", "fixtures": fixtures,
        "exhaustive_comparisons": comparisons,
        "maximum_integer_rounding_gap": max(case["integer_rounding_gap"] for case in comparisons),
        "sampled_coefficient_comparisons": sampled,
        "benchmark": {"cells": 48, "production_budget": 1392, "repeats": repeats,
                      "median_seconds": float(np.median([b["elapsed_seconds"] for b in benchmark])),
                      "allocations": benchmark},
    }
    identity = {"method": "scheduler_check", "seed": seed, "cases": cases, "repeats": repeats,
                "code_version": code_version()}
    folder = reserve_folder(root, identity)
    manifest = {**identity, "run_id": folder.name, "interpreter": sys.executable, "python": sys.version,
                "platform": platform.platform(), "numpy": np.__version__, "cvxpy": cp.__version__,
                "installed_solvers": cp.installed_solvers()}
    for name, payload in (("manifest.json", manifest), ("summary.json", report),
                          ("benchmark-pilot-summary.json", summary.to_dict())):
        with (folder / name).open("x", encoding="utf-8") as file:
            json.dump(payload, file, sort_keys=True, indent=2, allow_nan=False)
            file.write("\n")
    print(f"Scheduler checks {report['status']}, {len(comparisons)} exhaustive comparisons, "
          f"max integer gap {report['maximum_integer_rounding_gap']:.6g}, "
          f"median 48-cell time {report['benchmark']['median_seconds']:.6f}s -> {folder}")
    if not passed:
        raise ValueError(f"scheduler checks failed; evidence saved at {folder}")
    return folder

