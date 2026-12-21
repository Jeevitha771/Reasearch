import numpy as np
import pytest

from foqfl.config import BaselineMethod, Budget, Method, load_config
from foqfl.data import load_wdbc, preprocess, split_wdbc
from foqfl.federated import measure_round
from foqfl.gradients import conditional_covariance, full_covariance
from foqfl.partitions import Partition, partition
from foqfl.quantum import simulation_scope
from foqfl.scheduler import InfeasibleInput, static_weighted_counts, uniform_reference


PHASE19_WEIGHTS = np.array([12, 229, 157], dtype=float) / 398.0


def test_equal_weights_match_uniform_reference():
    weights = np.array([1 / 3, 1 / 3, 1 / 3])
    for total in (96, 904, 1392, 1904, 4904, 9904, 19904):
        for r in range(3):
            got = static_weighted_counts(weights, total, 48, minimum=2, round_index=r)
            assert int(got.sum()) == total
            assert int(got.min()) >= 2
            assert got.dtype.kind == "i"
            # Within each client and across equal-weight clients, counts differ by at most 1.
            assert int(got.max() - got.min()) <= 1
    assert np.array_equal(
        static_weighted_counts(weights, 1392, 48, minimum=2, round_index=0),
        uniform_reference(1392, 48, minimum=2, round_index=0),
    )


def test_unequal_phase19_weights_and_accounting():
    for total in (904, 1904, 4904, 9904, 19904):
        counts = static_weighted_counts(PHASE19_WEIGHTS, total, 48, minimum=2, round_index=0)
        assert counts.shape == (48,)
        assert int(counts.sum()) == total
        assert int(counts.min()) >= 2
        grouped = counts.reshape(3, 16)
        for i in range(3):
            # Uniform within every client.
            assert int(grouped[i].max() - grouped[i].min()) <= 1
        quotas = grouped.sum(axis=1)
        # Client 0 hits minimum 32 at total=904 (904 * 0.03015 = 27.26 < 32).
        if total == 904:
            assert int(quotas[0]) == 32
        else:
            # Otherwise every client is within 1 shot of its exact proportional share.
            assert np.all(np.abs(quotas - total * PHASE19_WEIGHTS) <= 1.0 + 1e-9)
        assert quotas[1] > quotas[2] > quotas[0]


def test_minimum_and_cap_binding():
    # Tiny client weight hits lower bound (8 cells * min 2 = 16).
    w_tiny = np.array([0.001, 0.699, 0.300])
    counts = static_weighted_counts(w_tiny, 120, 24, minimum=2, round_index=0)
    quotas = counts.reshape(3, 8).sum(axis=1)
    assert int(counts.sum()) == 120
    assert int(quotas[0]) == 16
    assert int(quotas[1] + quotas[2]) == 104
    # Remaining 104 split proportionally between 0.699 and 0.300.
    expected_1 = 104 * (0.699 / (0.699 + 0.300))
    assert abs(int(quotas[1]) - expected_1) <= 1.0

    # Cap binding on client 1.
    caps = np.full(24, 100, dtype=int)
    caps[8:16] = 6  # client 1 capped at 8*6 = 48
    counts_cap = static_weighted_counts(np.array([0.1, 0.7, 0.2]), 120, 24,
                                        minimum=2, maximum=caps, round_index=0)
    quotas_cap = counts_cap.reshape(3, 8).sum(axis=1)
    assert int(counts_cap.sum()) == 120
    assert int(quotas_cap[1]) == 48
    assert np.all(counts_cap <= caps) and np.all(counts_cap >= 2)


def test_deterministic_rounding_and_tie_rotation():
    w = np.array([0.5, 0.5])
    # Odd total 101 across 2 clients (16 cells/client): one gets 51, one gets 50.
    r0 = static_weighted_counts(w, 101, 32, minimum=2, round_index=0).reshape(2, 16).sum(axis=1)
    r1 = static_weighted_counts(w, 101, 32, minimum=2, round_index=1).reshape(2, 16).sum(axis=1)
    assert r0.tolist() == [51, 50]
    assert r1.tolist() == [50, 51]
    # Determinism: repeating the same call gives identical counts.
    assert np.array_equal(
        static_weighted_counts(PHASE19_WEIGHTS, 1904, 48, minimum=2, round_index=7),
        static_weighted_counts(PHASE19_WEIGHTS, 1904, 48, minimum=2, round_index=7),
    )


@pytest.mark.parametrize("kwargs", [
    {"weights": [0.0, 0.5, 0.5]},
    {"weights": [-0.1, 0.6, 0.5]},
    {"weights": [np.nan, 0.5, 0.5]},
    {"weights": [0.5, 0.4, 0.2]},
    {"weights": [0.5, 0.5], "cells": 45},
    {"weights": [0.5, 0.5], "round_index": -1},
    {"weights": [0.5, 0.5], "round_index": 1.5},
])
def test_invalid_inputs(kwargs):
    params = dict(weights=[0.2, 0.8], total=100, cells=16, minimum=2, round_index=0)
    params.update(kwargs)
    with pytest.raises(ValueError):
        static_weighted_counts(**params)


def test_infeasible_budget_and_caps():
    with pytest.raises(InfeasibleInput):
        static_weighted_counts([0.2, 0.8], 31, 16, minimum=2)
    with pytest.raises(InfeasibleInput):
        static_weighted_counts([0.2, 0.8], 100, 16, minimum=2, maximum=5)


def test_config_budget_matches_practical_uniform():
    cfg = load_config("configs/pilot.yaml")
    assert cfg.budget(BaselineMethod.STATIC_WEIGHTED) == cfg.budget(Method.PRACTICAL_UNIFORM)
    assert cfg.budget(BaselineMethod.STATIC_WEIGHTED) == Budget(48, 96, 0, 0, 1904)


def test_measure_round_accounting_and_no_pilot_or_direction():
    cfg = load_config("configs/smoke.yaml")
    raw = load_wdbc()
    split = split_wdbc(raw, seed=11)
    data = preprocess(raw, split)
    hospitals = partition(data.train, Partition.DIRICHLET, seed=11, clients=cfg.clients,
                          alpha=cfg.label_skew_alpha).hospitals
    theta = np.zeros(cfg.angles)
    with simulation_scope() as scope:
        result = measure_round(
            scope.sampled, cfg, data, hospitals, theta, cfg.seeds[0],
            BaselineMethod.STATIC_WEIGHTED, round_index=0,
        )
        assert scope.stats.measurement_shots == cfg.shots_per_round
        assert scope.stats.diagnostic_settings == 0
    s = result.summary
    assert s["method"] == "static_weighted"
    assert s["total_shots"] == cfg.shots_per_round
    assert s["discarded_shots"] == 0
    assert s["direction"] is None
    assert result.pilots is None
    assert s["actual_stage_shots"]["pilot"] == 0
    assert s["actual_stage_shots"]["validation_forward"] == 0
    assert s["actual_stage_shots"]["validation_shift"] == 0
    assert s["actual_stage_shots"]["production"] == cfg.budget(Method.PRACTICAL_UNIFORM).production
    assert s["allocation"]["status"] == "unguarded"
    assert s["allocation"]["reason"] == "static_client_weight_quotas"


def test_static_weighted_counts_preserve_exact_unbiasedness():
    # Because static_weighted_counts depends only on fixed p_i, total, cells, min, round_index,
    # both conditional_covariance and full_covariance hold without selection bias.
    client = np.repeat(np.arange(3), 1)
    counts = static_weighted_counts(PHASE19_WEIGHTS, 1904, 48, minimum=2, round_index=0).reshape(3, 8, 2)
    rng = np.random.default_rng(202)
    f = rng.uniform(-0.7, 0.7, 3)
    shifted = rng.uniform(-0.8, 0.8, (3, 8, 2))
    labels = np.array([-1.0, 1.0, -1.0])
    moments = full_covariance(f, shifted, labels, np.full(3, 32), counts, client, PHASE19_WEIGHTS)
    c = PHASE19_WEIGHTS
    exact_g = np.sum((c * (f - labels))[:, None] * ((shifted[..., 0] - shifted[..., 1]) / 2.0), axis=0)
    assert np.allclose(moments.mean, exact_g, rtol=0, atol=1e-14)
    assert np.all(np.isfinite(moments.covariance))
