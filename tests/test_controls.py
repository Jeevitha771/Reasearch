from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from foqfl.adaptive import CoordinateHistory, variance_observation, within_client_counts
from foqfl.config import AdaptiveMethod, Budget, Method, load_config
from foqfl.controls import LOGISTIC, METHOD_REGISTRY, logistic_fedavg, save_controls_smoke
from foqfl.data import LabeledRows
from foqfl.gradients import SharedResidual, ShiftSamples
from foqfl.sampling import ShotEstimate, Stage
from foqfl.scheduler import allocate


PILOT = Path(__file__).resolve().parents[1] / "configs" / "pilot.yaml"


def test_coordinate_history_lag_reset_zero_and_extremes():
    budget = Budget(8, 0, 0, 0, 96)
    initial = CoordinateHistory(11)
    np.testing.assert_array_equal(initial.counts(budget, 4, 2, 11, 0), budget.reference(0))
    zero = initial.updated([1, -1, 0, 1], np.zeros(4))
    np.testing.assert_array_equal(zero.counts(budget, 4, 2, 11, 1), budget.reference(1))
    with np.errstate(over="raise", invalid="raise"):
        history = initial.updated([1e308, -1e308, 0, 1], [1, 1, 1, 1])
        shots = history.counts(budget, 4, 2, 11, 1)
    assert shots.sum() == 96 and min(shots) >= 2
    assert shots[4] > shots[6] > shots[0] == shots[2]
    assert initial == CoordinateHistory(11)
    again = history.updated([0, 0, 1, -1], [0, 0, 0, 0])
    np.testing.assert_allclose(again.gradient, [1.8, -1.8, 0.1, 0.8])
    np.testing.assert_allclose(again.variance, np.full(4, 0.9))
    assert again.steps == 2 and history.steps == 1
    with pytest.raises(ValueError, match="history"):
        history.counts(budget, 4, 2, 22, 1)
    with pytest.raises(ValueError, match="history"):
        history.counts(budget, 4, 2, 11, 0)
    with pytest.raises(ValueError, match="nonnegative"):
        initial.updated([0], [-0.1])


def test_variance_from_finite_counts_uses_signed_cells_and_squared_weights():
    residual = SharedResidual(ShotEstimate([1, 0], 2), [1, 1])
    plus = np.zeros((2, 8, 2), dtype=int)
    plus[0, 0, 0] = 1
    plus[1, 1, :] = 1
    samples = ShiftSamples(ShotEstimate(plus, 2), Stage.PRODUCTION)
    observed = variance_observation(residual, samples, [0, 1], [0.25, 0.75])
    np.testing.assert_allclose(observed, [0.03125, 2.25, 0, 0, 0, 0, 0, 0])


def test_equal_client_budget_is_a_real_constraint_and_handles_zero_sites():
    budget = Budget(6, 0, 0, 0, 31)
    trace = np.array([100., 1., 0., 0., 1., 1.])
    counts = within_client_counts(trace, budget, 3, 2, 0)
    np.testing.assert_array_equal(counts, [9, 2, 5, 5, 5, 5])
    assert not np.array_equal(counts, allocate(trace, 31, minimum=2, mode="sqrt").shots)
    rotated = within_client_counts(np.zeros(6), budget, 3, 2, 1)
    np.testing.assert_array_equal(rotated.reshape(3, 2).sum(axis=1), [10, 11, 10])
    assert min(rotated) >= 2 and np.ptp(rotated) <= 1


def test_fedavg_averages_local_models_by_training_size():
    first = LabeledRows(np.array([0, 1]), np.array([[1., 0.], [3., 0.]]), np.array([1, 1]))
    second = LabeledRows(np.array([2]), np.array([[0., 4.]]), np.array([-1]))
    initial = np.zeros(3)
    # Local models [0.2, 0, 0.1] and [0, -0.4, -0.1] weighted 1:3.
    actual = logistic_fedavg(initial, [first, second], [10, 30], 0.2)
    np.testing.assert_allclose(actual, [0.05, -0.3, -0.05])
    np.testing.assert_array_equal(initial, np.zeros(3))


def audit_saved_smoke(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    manifest, summary = read("manifest.json"), read("summary.json")
    methods = [*Method, *AdaptiveMethod]
    assert summary["status"] == "passed" and manifest["method_registry"] == METHOD_REGISTRY
    assert set(summary["arms"]) == set(methods) | {LOGISTIC}
    assert summary["offline_exact_settings"] == 420
    assert all(arm["communication_rounds"] == 2 for arm in summary["arms"].values())
    classical = summary["arms"][LOGISTIC]
    assert classical["quantum_shots"] is None and classical["parameters"] == 5
    assert not list(folder.glob(f"{LOGISTIC}*.jsonl"))
    batches = [r["batch_digest"] for r in read(f"{LOGISTIC}.json")]
    total = 0
    for method in methods:
        rows = read(f"{method}.json")
        assert [r["batch_digest"] for r in rows] == batches
        assert rows[1]["theta_old"] == rows[0]["theta_new"]
        assert summary["arms"][method]["parameters"] == 8
        for index, row in enumerate(rows):
            totals, production = Counter(), {}
            with (folder / f"{method}-round-{index}.jsonl").open() as file:
                for line in file:
                    event = json.loads(line)
                    if event["kind"] == "DiscardRecord":
                        continue
                    ctx = event["context"]
                    assert ctx["method"] == method and ctx["round"] == index
                    totals[ctx["stage"]] += event["actual_shots"]
                    if ctx["stage"] == "production":
                        cell = (ctx["client"], ctx["example"], ctx["angle"], ctx["sign"])
                        assert cell not in production
                        production[cell] = event["actual_shots"]
            assert totals == Counter(row["actual_stage_shots"])
            assert sum(totals.values()) == row["total_shots"] == 2000
            assert len(production) == 48 and min(production.values()) >= 2
            assert list(production.values()) == row["allocation"]["shots"]
            if method == AdaptiveMethod.WITHIN_CLIENT:
                assert totals == {"train_forward": 96, "pilot": 384, "production": 1520}
                assert sorted(np.array(list(production.values())).reshape(3, 16).sum(axis=1)) == [506, 507, 507]
            if method == AdaptiveMethod.COORDINATE_EMA:
                assert totals == {"train_forward": 96, "production": 1904}
                assert row["history_after"]["steps"] == index + 1
            total += sum(totals.values())
    assert total == summary["total_quantum_shots"] == 28000
    differences = summary["different_production_cells_by_round"]
    assert differences["practical_uniform_vs_coordinate_ema"][0] == 0
    assert all(any(changes) for changes in differences.values())


def test_paired_smoke_and_ledger_files(tmp_path):
    config = load_config(PILOT)
    with pytest.raises(ValueError, match="two rounds"):
        save_controls_smoke(replace(config, rounds=1), tmp_path, 11)
    audit_saved_smoke(save_controls_smoke(config, tmp_path, 11))
