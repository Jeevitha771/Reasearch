from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from foqfl import federated, gradients
from foqfl.config import Method, load_config
from foqfl.data import LabeledRows, PreparedData, load_wdbc, preprocess, split_wdbc
from foqfl.partitions import Hospital, Partition, partition
from foqfl.quantum import ExactCircuit
from foqfl.randomness import Stream, rng
from foqfl.sampling import ShotRecord, Stage


@pytest.fixture(scope="module")
def config():
    return load_config(Path(__file__).resolve().parents[1] / "configs" / "pilot.yaml")


@pytest.fixture(scope="module")
def wdbc(config):
    source = load_wdbc()
    split = split_wdbc(source, 11)
    features = source.features.copy()
    # Transforming the sealed test features would raise on this input.
    features[split.test] = np.nan
    data = preprocess(replace(source, features=features), split)
    sites = partition(data.train, Partition.DIRICHLET, 11, config.clients,
                      alpha=config.label_skew_alpha).hospitals
    theta = rng(11, Stream.INITIALIZATION, 0).uniform(-0.5, 0.5, config.angles)
    return data, sites, theta


def _records(result, stage):
    return tuple(row for row in result.ledger.entries
                 if isinstance(row, ShotRecord) and row.context.stage == stage)


def test_all_methods_pair_inputs_and_check_real_ledgers(config, wdbc, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("the round called an offline exact diagnostic")
    for name in ("f", "shifted", "gradient", "loss_gradient"):
        monkeypatch.setattr(ExactCircuit, name, forbidden)
    results = {method: federated.run_round(config, *wdbc, 11, method) for method in Method}
    expected = {
        Method.GUARDED: (128, 384, 1392, 0),
        Method.UNIFORM_REFERENCE: (128, 384, 1392, 512),
        Method.TRACE_REFERENCE: (128, 384, 1392, 128),
        Method.PRACTICAL_TRACE: (0, 384, 1520, 0),
        Method.PRACTICAL_UNIFORM: (0, 0, 1904, 0),
    }
    for method, result in results.items():
        direction, pilot, production, discarded = expected[method]
        summary = result.summary
        stages = summary["actual_stage_shots"]
        assert (stages["train_forward"], stages["validation_forward"] + stages["validation_shift"],
                stages["pilot"], stages["production"]) == (96, direction, pilot, production)
        assert summary["total_shots"] == result.ledger.total_shots == 2000
        assert summary["discarded_shots"] == result.ledger.summary()["discarded_shots"] == discarded
        assert summary["measurement_accounting"] == "actual" and not summary["hypothetical"]
        assert summary["comparison_budget"] == ("matched_overhead" if direction else "practical")
        production_rows = _records(result, Stage.PRODUCTION)
        assert len(production_rows) == 48 and len(_records(result, Stage.TRAIN_FORWARD)) == 3
        assert all(row.context.sign == (1 if i % 2 == 0 else -1) for i, row in enumerate(production_rows))
        assert [row.actual_shots for row in production_rows] == summary["allocation"]["shots"]
        assert min(row.actual_shots for row in production_rows) >= 2
        assert summary["theta_old"] == wdbc[-1].tolist()
        assert summary["batch_digest"] == results[Method.GUARDED].summary["batch_digest"]
        assert summary["forward_positive_counts"] == results[Method.GUARDED].summary["forward_positive_counts"]
        if pilot:
            assert [r.plus_counts for r in _records(result, Stage.PILOT)] == [
                r.plus_counts for r in _records(results[Method.GUARDED], Stage.PILOT)
            ]
        if direction:
            assert summary["direction"]["unit"] == results[Method.GUARDED].summary["direction"]["unit"]
        assert summary["allocation"]["guard"]["role"] == (
            "enforced" if method == Method.GUARDED else "diagnostic" if direction else "unavailable"
        )


def test_weighted_update_matches_independent_counts_and_one_shared_residual(config, wdbc, monkeypatch):
    capture = {}
    real_summary = federated.summarize_pilots
    real_estimate = federated.estimate_gradient

    def summarize(residual, *args, **kwargs):
        capture["residual"] = residual
        return real_summary(residual, *args, **kwargs)

    def estimate(residual, *args, **kwargs):
        assert residual is capture["residual"]
        return real_estimate(residual, *args, **kwargs)

    monkeypatch.setattr(federated, "summarize_pilots", summarize)
    monkeypatch.setattr(federated, "estimate_gradient", estimate)
    data, hospitals, theta = wdbc
    config = replace(config, batch_size=2)
    original = theta.copy()
    result = federated.run_round(config, data, hospitals, theta, 11, Method.GUARDED)
    counts = np.zeros((3, 2, 8, 2))
    forward = np.zeros((3, 2))
    for row in _records(result, Stage.TRAIN_FORWARD):
        ctx = row.context
        forward[ctx.client, ctx.example] = 2 * row.plus_counts / row.actual_shots - 1
    for row in _records(result, Stage.PRODUCTION):
        ctx = row.context
        counts[ctx.client, ctx.example, ctx.angle, int(ctx.sign == -1)] = (
            2 * row.plus_counts / row.actual_shots - 1
        )
    labels = []
    for i, site in enumerate(hospitals):
        chosen = rng(11, Stream.BATCHES, 0, i).choice(len(site.rows.labels), 2, replace=False)
        labels.append(site.rows.labels[chosen])
    local = np.mean((forward - labels)[..., None] * (counts[..., 0] - counts[..., 1]) / 2, axis=1)
    weights = [len(site.rows.labels) / 398 for site in hospitals]
    expected_gradient = np.asarray(weights) @ local
    assert result.summary["weights"] == weights and len(set(weights)) == 3
    np.testing.assert_allclose(result.summary["gradient"], expected_gradient, atol=1e-15)
    np.testing.assert_allclose(result.summary["theta_new"],
                               original - config.learning_rate * expected_gradient, atol=1e-15)
    np.testing.assert_array_equal(theta, original)


def test_replay_and_production_independent_of_validation(config, wdbc, monkeypatch):
    addresses = []

    def record_rng(seed, stream, *indices):
        addresses.append((seed, stream, *indices))
        return rng(seed, stream, *indices)

    monkeypatch.setattr(gradients, "rng", record_rng)
    matched = federated.run_round(config, *wdbc, 11, Method.TRACE_REFERENCE)
    assert addresses == [
        (11, Stream.TRAIN_FORWARD, 0, 0), (11, Stream.VALIDATION, 0, 0),
        (11, Stream.VALIDATION, 0, 1), (11, Stream.PILOTS, 0, 1),
        (11, Stream.PRODUCTION, 0, 1),
    ]
    replay = federated.run_round(config, *wdbc, 11, Method.TRACE_REFERENCE)
    assert matched.summary == replay.summary
    assert matched.ledger.entries == replay.ledger.entries
    # For this check only, give practical trace the same production count budget.
    lower_total = replace(config, shots_per_round=2000 - 128)
    practical = federated.run_round(lower_total, *wdbc, 11, Method.PRACTICAL_TRACE)
    assert matched.summary["allocation"]["shots"] == practical.summary["allocation"]["shots"]
    for stage in (Stage.TRAIN_FORWARD, Stage.PILOT, Stage.PRODUCTION):
        assert [r.plus_counts for r in _records(matched, stage)] == [
            r.plus_counts for r in _records(practical, stage)
        ]
    assert not _records(practical, Stage.VALIDATION_SHIFT)


def test_zero_direction_still_charges_validation_and_uses_reference(config):
    def rows(size):
        return LabeledRows(np.arange(size), np.zeros((size, 4)), np.ones(size, dtype=int))
    sites = tuple(Hospital(rows(i), i / 9) for i in (2, 3, 4))
    data = PreparedData(rows(9), rows(2), np.array([999]), None)
    result = federated.run_round(config, data, sites, np.zeros(8), 11, Method.GUARDED)
    summary = result.summary
    assert not summary["direction"]["defined"] and summary["direction"]["measured_shots"] == 128
    allocation = summary["allocation"]
    assert allocation["fallback_reason"] == "undefined_validation_direction"
    assert allocation["shots"] == allocation["reference"] == [29] * 48
    assert allocation["guard"]["passed"] is None
    assert summary["total_shots"] == 2000 and summary["discarded_shots"] == 384


def test_infeasible_budget_rejected_before_sampling(config, wdbc, monkeypatch):
    def forbidden():
        pytest.fail("infeasible round opened a simulator")
    monkeypatch.setattr(federated, "simulation_scope", forbidden)
    # Simulate a bad budget from an external caller bypassing RunConfig construction.
    invalid = replace(config)
    object.__setattr__(invalid, "shots_per_round", 703)
    with pytest.raises(ValueError, match="requires at least 704"):
        federated.run_round(invalid, *wdbc, 11, Method.GUARDED)


def test_audit_rejects_per_sign_swap_even_with_correct_total(config, wdbc, monkeypatch):
    audit = federated._audit_ledger

    def with_swapped_signs(ledger, *args):
        entries = list(ledger.entries)
        positions = [i for i, row in enumerate(entries)
                     if isinstance(row, ShotRecord) and row.context.stage == Stage.PRODUCTION]
        i, j = next((i, j) for i, j in zip(positions[::2], positions[1::2])
                    if entries[i].actual_shots != entries[j].actual_shots)
        entries[i] = replace(entries[i], context=replace(entries[i].context, sign=-1))
        entries[j] = replace(entries[j], context=replace(entries[j].context, sign=1))
        return audit(SimpleNamespace(entries=entries), *args)

    monkeypatch.setattr(federated, "_audit_ledger", with_swapped_signs)
    # An odd remainder gives one pair with unequal signs.
    odd = replace(config, shots_per_round=2001)
    with pytest.raises(RuntimeError, match="round ledger mismatch"):
        federated.run_round(odd, *wdbc, 11, Method.PRACTICAL_UNIFORM)
