from itertools import product
from hashlib import sha256
import json

import numpy as np
import pytest
from sklearn.metrics import auc, precision_recall_curve

from foqfl.training import validation_metrics
from scripts.analyze_results import paired_bootstrap
from scripts.reconstruct_results import reconstruct


def test_bootstrap_resamples_paired_seed_differences():
    pairs = np.array([-.01, .03, .1])
    wanted = np.quantile([np.mean(r) for r in product(pairs, repeat=3)], [.025, .975])
    result = paired_bootstrap(pairs)
    assert result["pairs"] == 3 and result["resamples"] == 27
    np.testing.assert_array_equal(result["interval"], wanted)
    values = np.linspace(-.02, .05, 10)
    assert paired_bootstrap(values) == paired_bootstrap(values)
    assert paired_bootstrap(values)["resamples"] == 50000
    with pytest.raises(ValueError, match="paired seed"):
        paired_bootstrap([[1, 2], [3, 4]])


def test_average_precision_uses_ranking_and_is_distinct_from_trapezoids():
    labels = np.array([1, -1, 1, -1])
    scores = np.array([.95, .85, .65, .2])
    metrics = validation_metrics(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    assert metrics["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert metrics["average_precision"] != pytest.approx(auc(recall, precision))
    assert metrics["average_precision"] != validation_metrics(labels, scores >= .5)["average_precision"]


def test_reconstruction_refuses_changed_aggregate_bytes():
    files = {}
    panel = "frozen"

    def put(name, value):
        payload = json.dumps(value).encode()
        files[f"{panel}/{name}"] = payload
        return sha256(payload).hexdigest()

    primary = {"metric": "average_precision", "contrast": ["guarded_box", "practical_uniform"]}
    digest = put("protocol.json", {"plan": {
        "shards": {"primary": {"methods": primary["contrast"], "seeds": [12, 13]}},
        "evaluation_seeds": {"12": 22, "13": 23}, "evaluation": {"primary": primary},
    }})
    diffs, hashes = {}, {}
    for seed, a, b in ((12, .90, .92), (13, .91, .90)):
        arms = {"guarded_box": {"metrics": {"average_precision": a}},
                "practical_uniform": {"metrics": {"average_precision": b}}}
        name = f"test-results/seed-{seed}.json"
        diffs[str(seed)] = {"average_precision": a - b}
        hashes[name] = put(f"primary/{name}", {"seed": seed, "evaluation_seed": seed + 10, "arms": arms})
    hashes["summary.json"] = put("primary/summary.json", {
        "status": "complete", "completed_cells": 4,
        "paired_guarded_minus_baseline": {"practical_uniform": {
            "by_seed": diffs, "intervals": {"average_precision": {"mean_difference": -.005}},
        }},
    })
    put("primary/completion-lock.json", {"protocol_sha256": digest, "shard_file_hashes": hashes})
    assert reconstruct(files.__getitem__, panel)["mean_difference"] == pytest.approx(-.005)
    files[f"{panel}/primary/test-results/seed-12.json"] += b" "
    with pytest.raises(ValueError, match="hash mismatch"):
        reconstruct(files.__getitem__, panel)
