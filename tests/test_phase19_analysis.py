from dataclasses import replace
from pathlib import Path

import pytest

from foqfl.config import load_config
from scripts.phase19_analysis import summarize
from scripts.phase19_sweep import BUDGETS, GUARD, MATCHED, METHODS, PRACTICAL, REPEATS


def test_all_budgets_preserve_fixed_overhead_and_production_minimum():
    base = load_config(Path("configs/pilot.yaml"))
    for budget in BUDGETS:
        cfg = replace(base, shots_per_round=budget)
        for method in METHODS:
            b = cfg.budget(method)
            assert b.forward+b.direction+b.pilots+b.production == budget
            assert min(b.reference(29)) >= cfg.min_production_per_sign
        assert cfg.budget(PRACTICAL).production-cfg.budget(GUARD).production == 512


def test_sweep_summary_uses_paired_seed_differences_and_excludes_missing_directions():
    seeds = [103, 101]
    manifest = {"anchors": [{"seed": seed, "checkpoint": 10} for seed in seeds],
                "fixed_config": {"seeds": seeds}, "repeats": REPEATS}
    rows = []
    for budget in BUDGETS:
        for seed in seeds:
            for repeat in range(REPEATS):
                for method in METHODS:
                    gap = (.5 if seed == 103 else -1.5) if method == GUARD else 0.0
                    rows.append({
                        "budget": budget, "seed": seed, "checkpoint": 10, "repeat": repeat, "method": method.value,
                        "mse": 2 + gap, "conditional_mse": 2 + gap,
                        "directional_variance": None if repeat == 0 else 1 + .1*gap,
                        "runtime_seconds": .011, "stages": {"production": budget}, "discarded_shots": 0,
                        "fallback": False, "allocation_status": "uniform_reference", "at_reference": True,
                        "increase_vs_uniform_reference": None if repeat == 0 else gap > 0,
                        "increase_vs_practical_uniform": None if repeat == 0 else gap > 0,
                        "interval_audit": None,
                    })
    result = summarize(manifest, {"rows": rows, "accounting": {}})
    budget = result["by_budget"]["1000"]
    assert budget["methods"][GUARD]["seed_values"]["mse"] == [2.5, .5]
    assert budget["guarded_minus_baseline"][MATCHED]["mse"] == {"mean": -.5, "low": -1.5, "high": .5}
    assert budget["methods"][GUARD]["increases_vs_matched_uniform"] == {
        "events": REPEATS-1, "eligible": 2*(REPEATS-1), "rate": .5,
    }
    assert budget["methods"][GUARD]["metrics"]["runtime_ms"]["mean"] == pytest.approx(11)
