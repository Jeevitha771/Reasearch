from pathlib import Path

import numpy as np

from foqfl.config import Method, load_config
from foqfl.data import LabeledRows, PreparedData
from foqfl.fixed_states import evaluate_state, measure_paired, reference_states
from foqfl.partitions import Hospital
from foqfl.quantum import ExactCircuit
from foqfl.sampling import ShotRecord, Stage


def _fixture():
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "pilot.yaml")
    random = np.random.default_rng(101)
    features = random.uniform(-1, 1, (12, 4))
    rows = LabeledRows(np.arange(12), features, np.resize([-1, 1, 1], 12))
    hospitals = tuple(Hospital(rows.take(i), len(i) / 12) for i in (
        np.arange(3), np.arange(3, 7), np.arange(7, 12),
    ))
    proxy = LabeledRows(np.arange(12, 16), random.uniform(-1, 1, (4, 4)), np.ones(4))

    class Sealed:
        def __array__(self, *args, **kwargs):
            raise AssertionError("accessed sealed test data")

        def __getitem__(self, key):
            raise AssertionError("indexed sealed test data")

    return config, PreparedData(rows, proxy, Sealed(), None), hospitals, random.uniform(-0.5, 0.5, 8)


def test_paired_policies_use_only_finite_counts_and_cache_allocations(monkeypatch):
    config, data, hospitals, theta = _fixture()

    def forbidden(*args, **kwargs):
        raise AssertionError("opened the analytical oracle during a policy call")

    for name in ("f", "shifted", "gradient", "loss_gradient"):
        monkeypatch.setattr(ExactCircuit, name, forbidden)
    groups, stats = measure_paired(config, data, hospitals, theta, 11, 0, 3)
    assert stats["diagnostic_settings"] == 0
    assert stats["measurement_shots"] == 4 * 5 * 2000
    assert stats["cache_hits"] > 0
    counts = set()
    for i, group in enumerate(groups):
        uniform = group[Method.UNIFORM_REFERENCE]
        assert uniform.summary["allocation_cache_hit"] == (i > 0)
        assert uniform.ledger.total_shots == 2000
        counts.add(tuple(row.plus_counts for row in uniform.ledger.entries
                         if isinstance(row, ShotRecord) and row.context.stage == Stage.PRODUCTION))
        assert row_count(group[Method.PRACTICAL_UNIFORM], Stage.PILOT) == 0
    assert len(counts) == len(groups)


def row_count(result, stage):
    return sum(isinstance(row, ShotRecord) and row.context.stage == stage
               for row in result.ledger.entries)


def test_two_cost_layers_and_offline_oracle_accounting():
    config, data, hospitals, theta = _fixture()
    state, decisions = evaluate_state(config, data, hospitals, theta, 11, 0, 2, 256)
    fixed = [row for row in decisions if row["experiment"] == "fixed_decision"]
    assert len(decisions) == 15 and len(fixed) == 5
    assert state["sampler_stats"]["measurement_shots"] == 30_000
    assert state["exact_stats"]["measurement_shots"] == 0
    assert state["exact_stats"]["diagnostic_settings"] == (3 + 4) * 17
    for row in fixed:
        method = Method(row["method"])
        assert row["resampling"]["actual_shots"] == 256 * config.budget(method).production
        assert row["resampling"]["passed"]
    guarded = next(row for row in fixed if row["method"] == Method.GUARDED)
    assert guarded["allocation"]["guard"]["passed"]
    assert guarded["interval_audit"]["protected_family_covered"]
    assert not guarded["interval_audit"]["covered_guard_violation"]
    practical = next(row for row in fixed if row["method"] == Method.PRACTICAL_UNIFORM)
    assert practical["directional_change_vs_practical_uniform"] == 0
    assert practical["actual_stage_shots"]["validation_forward"] == 0
    assert all(len(arm["squared_errors"]) == 2 for arm in state["full_sampling"].values())


def test_checkpoints_come_from_one_measured_reference():
    config, data, hospitals, _ = _fixture()
    states, costs = reference_states(config, data, hospitals, 11, (0, 2, 4))
    assert list(states) == [0, 2, 4]
    assert costs == [2000] * 4
    assert not np.array_equal(states[0], states[2])
    assert not np.array_equal(states[2], states[4])
