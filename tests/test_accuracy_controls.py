from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from foqfl.accuracy_controls import (
    ACCURACY_ROWS, ACCURACY_SHOTS, AccuracyMethod, aggregate_accuracy, draw_accuracy_rows,
    run_accuracy_round, sample_correct,
)
from foqfl.config import load_config
from foqfl.data import load_wdbc, preprocess, split_wdbc
from foqfl.federated import draw_round_batches
from foqfl.partitions import Partition, partition
from foqfl.quantum import ExactCircuit
from foqfl.randomness import Stream, rng
from foqfl.sampling import ShotEstimate, Stage


def test_normalized_accuracy_weights_and_client_division():
    gradients = np.array([[4., 0.], [64., 64.], [0., 4.]])
    size_weights = np.array([0.5, 0.25, 0.25])
    summed, weights = aggregate_accuracy(gradients, [1, 0, 3], size_weights, AccuracyMethod.WEIGHTED_SUM)
    divided, _ = aggregate_accuracy(gradients, [1, 0, 3], size_weights, AccuracyMethod.CLIENT_MEAN)
    np.testing.assert_array_equal(weights, [0.25, 0., 0.75])
    np.testing.assert_array_equal(summed, [1., 3.])
    np.testing.assert_array_equal(divided, np.array([1., 3.]) / 3)
    np.testing.assert_allclose(0.1 * summed, 0.3 * divided)


@pytest.mark.parametrize("method, divisor", [(AccuracyMethod.WEIGHTED_SUM, 1), (AccuracyMethod.CLIENT_MEAN, 3)])
def test_all_zero_uses_size_weights_with_the_selected_divisor(method, divisor):
    size_weights = np.array([0.5, 0.25, 0.25])
    gradients = np.array([[4., 0.], [64., 64.], [0., 4.]])
    gradient, weights = aggregate_accuracy(gradients, [0, 0, 0], size_weights, method)
    np.testing.assert_array_equal(weights, size_weights)
    np.testing.assert_array_equal(gradient, np.array([18., 17.]) / divisor)


def test_accuracy_threshold_includes_ties_with_malignant():
    def measure(features, theta, shots, random, *, contexts):
        assert shots == ACCURACY_SHOTS
        assert [(ctx.stage, ctx.client, ctx.example) for ctx in contexts] == [
            (Stage.ACCURACY_FORWARD, 0, i) for i in range(ACCURACY_ROWS)
        ]
        return ShotEstimate([7, 8, 8, 9], shots)

    local = SimpleNamespace(angles=np.zeros((4, 4)), labels=[-1, 1, -1, 1])
    correct = sample_correct(SimpleNamespace(measure=measure), (local,), np.zeros(8), 11,
                             AccuracyMethod.WEIGHTED_SUM, 0)
    np.testing.assert_array_equal(correct, [3])


def test_accuracy_uses_only_disjoint_local_training_rows_and_balances_ledger(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("accuracy control called an offline exact diagnostic")

    for name in ("f", "shifted", "gradient", "loss_gradient"):
        monkeypatch.setattr(ExactCircuit, name, forbidden)
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "pilot.yaml")
    seed = config.seeds[0]
    source = load_wdbc()
    split = split_wdbc(source, seed)
    features, labels = source.features.copy(), source.labels.copy()
    features[split.test] = np.nan
    labels[np.concatenate([split.validation, split.test])] = 0
    data = preprocess(replace(source, features=features, labels=labels), split)
    hospitals = partition(data.train, Partition.DIRICHLET, seed, config.clients,
                          alpha=config.label_skew_alpha).hospitals
    theta = rng(seed, Stream.INITIALIZATION, 0).uniform(-0.5, 0.5, config.angles)
    batches = draw_round_batches(config, hospitals, seed, 0)
    subsets = draw_accuracy_rows(hospitals, batches, seed, 0)
    for subset, batch, hospital in zip(subsets, batches, hospitals, strict=True):
        chosen = set(subset.indices)
        assert len(chosen) == ACCURACY_ROWS
        assert chosen <= set(hospital.rows.indices) <= set(split.train)
        assert chosen.isdisjoint(batch.indices)
        assert chosen.isdisjoint(split.validation) and chosen.isdisjoint(split.test)

    summary, ledger = run_accuracy_round(config, hospitals, theta, seed, AccuracyMethod.WEIGHTED_SUM)
    assert ledger.total_shots == 2000
    assert ledger.summary()["stage_shots"] == {"train_forward": 96, "accuracy_forward": 192, "production": 1712}
    assert ledger.summary()["discarded_shots"] == 0
    accuracy = [row for row in ledger.entries if row.context.stage is Stage.ACCURACY_FORWARD]
    assert [(row.context.client, row.context.example, row.actual_shots) for row in accuracy] == [
        (site, i, 16) for site in range(3) for i in range(4)
    ]
    production = [row.actual_shots for row in ledger.entries if row.context.stage is Stage.PRODUCTION]
    assert len(production) == 48 and set(production) == {35, 36}
    assert production == summary["production_counts"]
