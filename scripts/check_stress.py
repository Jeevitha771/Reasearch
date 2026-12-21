"""Verify a saved phase 13 stress run from its manifest and round records."""

import argparse
from collections import Counter
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from foqfl.config import Budget, Method
from foqfl.stress import METHODS, conditional_break_even


def _check_round(row, plan, config, index, method, cadence, previous):
    stage = row["actual_stage_shots"]
    assert sum(stage.values()) == row["total_shots"] == config["shots_per_round"]
    assert stage["train_forward"] == plan["forward"]
    assert stage["validation_forward"] + stage["validation_shift"] == plan["direction"]
    assert stage["pilot"] == plan["pilots"]
    assert stage["production"] == plan["production"] == row["budget"]
    counts = row["production_counts"]
    assert len(counts) == plan["cells"] and sum(counts) == plan["production"]
    assert min(counts) >= config["min_production_per_sign"]
    reference = list(Budget(**plan).reference(index))
    assert row["matched_uniform_counts"] == reference
    if method == Method.PRACTICAL_UNIFORM:
        assert row["direction_age"] is None and row["direction_unit"] is None
        assert row["direction_source_round"] is None and row["direction_defined"] is None
        assert counts == reference
    else:
        age = index % cadence
        assert row["direction_age"] == age and row["direction_source_round"] == index - age
        assert row["direction_refreshed"] is (age == 0)
        assert row["direction_defined"] is (row["direction_unit"] is not None)
        if age:
            assert row["direction_unit"] == previous["direction_unit"]
        if method == Method.UNIFORM_REFERENCE:
            assert counts == reference
            assert row["discarded_shots"] == plan["direction"] + plan["pilots"]
    assert all(isfinite(row[key]) and row[key] >= 0 for key in
               ("error_sq_vs_noisy", "error_sq_vs_ideal", "noisy_to_ideal_sq", "exact_conditional_trace"))


def _check_seed(report, case):
    config, cadence = case["config"], case["scenario"]["refresh"]
    seeds, rounds = config["seeds"], config["rounds"]
    assert report["seed"] in seeds and len(report["frozen"]) == rounds
    assert report["actual_shots"] == (5 * rounds - 2) * config["shots_per_round"]
    prevalence = report["training_malignant_fraction"]
    ordered = sorted(range(config["clients"]), key=lambda i: (prevalence[i], i))
    half = config["clients"] // 2
    severe = ordered[-half:] if case["scenario"]["assignment"] == "aligned" else ordered[:half]
    expected_profiles = [0.02 if i in severe else 0.005 for i in range(config["clients"])]
    assert report["site_depolarizing_probabilities"] == expected_profiles
    guarded, matched, practical = METHODS
    for method in METHODS:
        training = report["trajectories"][method]
        assert len(training) == rounds
        for index, row in enumerate(training):
            plan = case["budgets"][method][index]
            previous = training[index - 1] if index else None
            _check_round(row, plan, config, index, method, cadence, previous)
            frozen = report["frozen"][index]
            assert frozen["index"] == index
            assert frozen["additional_measured_shots"] == (2 * config["shots_per_round"] if index else 0)
            previous = report["frozen"][index - 1]["methods"][method] if index else None
            _check_round(frozen["methods"][method], plan, config, index, method, cadence, previous)
            if index == 0 or method == practical:
                assert frozen["methods"][method] == row
    for frozen in report["frozen"]:
        g, m, p = (frozen["methods"][method] for method in METHODS)
        assert g["direction_unit"] == m["direction_unit"]
        assert g["noisy_to_ideal_sq"] == m["noisy_to_ideal_sq"] == p["noisy_to_ideal_sq"]
        estimate = conditional_break_even(g["exact_conditional_trace"], g["budget"],
                                          g["total_shots"] - g["budget"], p["exact_conditional_trace"])
        actual = frozen["guarded_break_even_total"]
        assert actual is None if estimate is None else isclose(actual, estimate, rel_tol=1e-12)
    assert report["diagnostics"]["noisy_exact_settings"] > 0
    assert report["diagnostics"]["ideal_exact_settings"] > 0


def audit(folder):
    def read(path):
        return json.loads((folder / path).read_text(encoding="utf-8"))

    manifest, summary = read("manifest.json"), read("summary.json")
    assert manifest["run_id"] == folder.name and summary["status"] == "passed"
    assert set(summary["conditions"]) == set(manifest["plan"])
    if manifest["suite"] == "smoke":
        assert read("noise-checks.json")["status"] == "passed"
    checked_shots = 0
    for name, case in manifest["plan"].items():
        result = summary["conditions"][name]
        assert result == read(f"{name}/summary.json")
        reports = []
        for seed in case["config"]["seeds"]:
            report = read(f"{name}/seed-{seed}.json")
            assert report["seed"] == seed
            _check_seed(report, case)
            reports.append(report)
        shots = sum(report["actual_shots"] for report in reports)
        assert shots == result["measured_shots"]
        assert result["frozen_rounds"] == sum(len(report["frozen"]) for report in reports)
        statuses = Counter(row["methods"][Method.GUARDED]["status"]
                           for report in reports for row in report["frozen"])
        assert statuses == result["guarded_statuses"]
        break_even = [row["guarded_break_even_total"] for report in reports for row in report["frozen"]
                      if row["guarded_break_even_total"] is not None]
        assert (median(break_even) if break_even else None) == result["break_even_median_total"]
        checked_shots += shots
    assert checked_shots == summary["total_measured_shots"]
    print(f"Verified {len(manifest['plan'])} cases and {checked_shots:,} measured sweep shots in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    audit(parser.parse_args().run)
