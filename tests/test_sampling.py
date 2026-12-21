from dataclasses import FrozenInstanceError
import json

import numpy as np
import pytest

from foqfl.quantum import simulation_scope
from foqfl.randomness import Stream, rng
from foqfl.sampling import (
    DiscardRecord, ShotContext, ShotEstimate, ShotLedger, ShotRecord, Stage, _draw_pauli,
)


def test_seeded_counts_boundaries_and_discard_accounting(tmp_path):
    p = np.array([0, 0.25, 1])
    ledger = ShotLedger()
    contexts = tuple(ShotContext(Stage.PILOT, "test", 2, 1, 0, j, 1) for j in range(3))
    result = _draw_pauli(p, [2, 30, 7], rng(11, Stream.PILOTS), ledger, contexts)
    replay = _draw_pauli(p, [2, 30, 7], rng(11, Stream.PILOTS), ShotLedger(), contexts)
    assert np.array_equal(result.plus_counts, replay.plus_counts)
    assert result.plus_counts[0] == 0 and result.plus_counts[2] == 7
    assert np.array_equal(result.mean, 2 * result.plus_counts / result.shots - 1)
    assert ledger.total_shots == 39
    before = ledger.entries
    ledger.discard(0, "unused pilots")
    assert ledger.entries[:3] == before
    assert isinstance(ledger.entries[-1], DiscardRecord)
    assert ledger.summary()["discarded_shots"] == ledger.total_shots == 39
    with pytest.raises(FrozenInstanceError):
        ledger.entries[0].actual_shots = 0
    ledger.save(tmp_path / "shots.jsonl")
    rows = [json.loads(line) for line in (tmp_path / "shots.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and sum(r.get("actual_shots", 0) for r in rows) == 39


def test_vectorized_repetitions_account_for_all_outcomes():
    ledger = ShotLedger()
    result = _draw_pauli([0.2, 0.8], [3, 7], rng(11, Stream.PRODUCTION), ledger, repetitions=10000)
    assert result.plus_counts.shape == (10000, 2)
    assert ledger.total_shots == 100000
    for i, record in enumerate(ledger.entries):
        assert record.actual_shots == int(result.shots[:, i].sum())
        assert record.plus_counts == int(result.plus_counts[:, i].sum())
        assert record.repetitions == 10000


@pytest.mark.parametrize("probability", [-0.1, 1.1, np.nan, np.inf, 0.5 + 1j])
def test_invalid_probabilities(probability):
    ledger = ShotLedger()
    with pytest.raises(ValueError, match="probabilities"):
        _draw_pauli(probability, 3, rng(11, Stream.PRODUCTION), ledger)
    assert ledger.total_shots == 0


def test_roundoff_is_clipped_but_not_gross_invalidity():
    result = _draw_pauli([-1e-14, 1 + 1e-14], 10, rng(11, Stream.PRODUCTION), ShotLedger())
    assert result.plus_counts.tolist() == [0, 10]


@pytest.mark.parametrize("shots", [0, -1, 3.5, True, 2**64 - 1])
def test_invalid_counts(shots):
    with pytest.raises(ValueError, match="shots"):
        _draw_pauli(0.5, shots, rng(11, Stream.PRODUCTION), ShotLedger())


def test_counts_are_valid_and_immutable():
    with pytest.raises(ValueError, match="positive counts"):
        ShotEstimate([4], [3])
    with pytest.raises(ValueError, match="positive counts"):
        ShotEstimate([0.5], [3])
    result = ShotEstimate([1], [3])
    with pytest.raises(ValueError):
        result.plus_counts[0] = 2


def test_scope_records_every_measurement_and_fresh_draw():
    with simulation_scope() as scope:
        random = rng(22, Stream.PRODUCTION)
        x, theta = np.array([0.3, 0.7, -0.6, 1.1]), np.linspace(-0.4, 0.9, 8)
        context = (ShotContext(Stage.PRODUCTION, "test", 1, 2, 0, 3, -1),)
        first = scope.sampled.measure(x, theta, 31, random, contexts=context)
        second = scope.sampled.measure(x, theta, 29, random, contexts=context)
        rows = scope.sampled.ledger.entries
        assert len(rows) == 2 and all(isinstance(row, ShotRecord) for row in rows)
        assert [r.actual_shots for r in rows] == [first.shots, second.shots]
        assert scope.sampled.ledger.total_shots == scope.stats.measurement_shots == 60
        assert scope.stats.simulated_settings == 1
        assert not hasattr(first, "probability") and not hasattr(scope.sampled, "f")

