"""Audit a completed frozen evaluation without opening WDBC rows."""

import argparse
from collections import Counter
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from foqfl.evaluation import status_panel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(panel):
    locked = status_panel(panel)
    assert locked["status"] == "complete" and not locked["pending_shards"]
    plan = read(panel / "protocol.json")["plan"]
    shard = panel / locked["shard"]
    manifest = read(shard / "run-manifest.json")
    seal = read(shard / "training-seal.json")
    seeds = plan["shards"][locked["shard"]]["seeds"]
    methods = plan["eligible_methods"]
    n_test = manifest["split_sizes"]["test"]
    cells = {(s, m) for s in seeds for m in methods}
    assert len(cells) == locked["planned_cells"] == locked["completed_cells"]
    assert {(r["training_seed"], r["method"]) for r in manifest["planned_cells"]} == cells
    assert set(seeds).isdisjoint(plan["evaluation_seeds"].values())
    rounds = plan["config"]["rounds"]
    training_shots = 0
    guarded_statuses = Counter()
    for seed, method in cells:
        cost = seal["accounting"][f"{seed}/{method}"]
        assert cost["rounds"] == rounds and cost["shots"] == rounds * plan["config"]["shots_per_round"]
        assert sum(cost["statuses"].values()) == rounds
        if method == "guarded_box":
            guarded_statuses.update(cost["statuses"])
        training_shots += cost["shots"]
    assert training_shots == locked["training_shots"]
    assert dict(guarded_statuses) == locked["guard_statuses"]

    evaluation_shots = 0
    metric_rows = {}
    for seed in seeds:
        sample = read(shard / "test-results" / f"seed-{seed}.json")
        assert sample["evaluation_seed"] == plan["evaluation_seeds"][str(seed)]
        assert sample["test_size"] == n_test and set(sample["arms"]) == set(methods)
        for method, arm in sample["arms"].items():
            cost = arm["evaluation_cost"]
            assert cost["shots"] == n_test * plan["evaluation"]["shots_per_row"]
            assert cost["exact_settings"] == 0 and cost["measurement_calls"] == 1
            evaluation_shots += cost["shots"]
            metrics = arm["metrics"]
            counts = metrics["confusion"]
            tn, fp, fn, tp = (counts[k] for k in ("tn", "fp", "fn", "tp"))
            assert tn + fp + fn + tp == n_test
            assert isclose(metrics["malignant_recall"], tp / (tp + fn))
            assert isclose(metrics["macro_f1"], (tp / (2 * tp + fp + fn)) + (tn / (2 * tn + fp + fn)))
            assert all(0 <= metrics[k] <= 1 for k in ("average_precision", "malignant_recall", "macro_f1"))
            metric_rows[seed, method] = metrics
    assert evaluation_shots == locked["evaluation_shots"] and locked["evaluation_exact_settings"] == 0

    guarded = plan["evaluation"]["primary"]["contrast"][0]
    for baseline, comparison in locked["paired_guarded_minus_baseline"].items():
        for key, interval in comparison["intervals"].items():
            diffs = [metric_rows[seed, guarded][key] - metric_rows[seed, baseline][key] for seed in seeds]
            center = mean(diffs)
            half = float(t.ppf(.975, len(seeds) - 1) * stdev(diffs) / sqrt(len(seeds)))
            assert all(comparison["by_seed"][str(seed)][key] == diff for seed, diff in zip(seeds, diffs))
            assert isclose(interval["mean_difference"], center, abs_tol=1e-14)
            assert all(isclose(bound, value, abs_tol=1e-14)
                       for bound, value in zip(interval["ci95"], (center - half, center + half)))
    print(f"Verified the completion lock, {len(cells)} paired cells, {training_shots:,} training shots "
          f"and {evaluation_shots:,} test shots.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    audit(parser.parse_args().panel)
