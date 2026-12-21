from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from foqfl import evaluation
from foqfl.config import Method
from foqfl.data import load_wdbc, split_wdbc
from foqfl.evaluation_protocol import EVALUATION_SEEDS, TRAINING_SEEDS, freeze_panel, load_protocol, planned_cells


PILOT = Path("configs/pilot.yaml")


def test_frozen_panel_binds_methods_seeds_environment_and_budget(tmp_path):
    panel = freeze_panel(PILOT, tmp_path)
    plan = load_protocol(panel, verify_environment=True)
    assert len(planned_cells(plan)) == 30
    assert set(TRAINING_SEEDS).isdisjoint(EVALUATION_SEEDS)
    assert set(TRAINING_SEEDS).isdisjoint({11, 22, 33})
    assert all(sum(b[k] for k in ("forward", "direction", "pilots", "production")) == 2000
               for b in plan["training"]["budget_per_round_by_method"].values())
    assert plan["evaluation"]["shots_per_row"] == 1024
    path = panel / "protocol.json"
    raw = json.loads(path.read_text())
    raw["plan"]["config"]["rounds"] -= 1
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="frozen content"):
        load_protocol(panel)


def test_resume_keeps_previous_checkpoint_and_never_reads_poisoned_holdout(tmp_path_factory, monkeypatch):
    panel = freeze_panel(PILOT, tmp_path_factory.mktemp("e", numbered=False))
    source = load_wdbc()
    split = split_wdbc(source, 11)
    features = source.features.copy()
    features[split.test] = np.nan
    monkeypatch.setattr(evaluation, "load_wdbc", lambda: replace(source, features=features))

    def forbidden(*args, **kwargs):
        pytest.fail("incomplete panel attempted test scoring")

    monkeypatch.setattr(evaluation, "_evaluate_test", forbidden)
    initial = evaluation.run_panel(panel, shard_name="primary", max_new_rounds=1)
    assert initial["recorded_training_rounds"] == 1
    assert not initial["training_sealed"] and initial["recorded_test_seeds"] == 0
    first = panel / "primary/training/seed-101/guarded_box/round-0000.json"
    original = first.read_bytes()
    second = evaluation.run_panel(panel, shard_name="primary", max_new_rounds=1)
    assert second["recorded_training_rounds"] == 2
    assert first.read_bytes() == original
    assert not (panel / "primary/test-results").exists()
    edited = json.loads(original)
    edited["ledger"][0]["actual_shots"] -= 1
    first.write_text(json.dumps(edited))
    with pytest.raises(RuntimeError, match="ledger mismatch"):
        evaluation.run_panel(panel, shard_name="primary", max_new_rounds=1)


def test_evaluator_cannot_access_test_features_without_training_seal(tmp_path):
    class Sealed:
        @property
        def features(self):
            pytest.fail("test data opened before verifying training seal")

    with pytest.raises(ValueError, match="training seal"):
        evaluation._evaluate_test(tmp_path, {}, Sealed(), None, None, None, {})


def test_finite_evaluation_rng_is_paired_and_has_own_costs():
    angles = np.full((5, 4), 0.2)
    theta = np.full(8, -0.1)
    left, cost = evaluation._scores(angles, theta, EVALUATION_SEEDS[0], 512, Method.GUARDED)
    right, _ = evaluation._scores(angles, theta, EVALUATION_SEEDS[0], 512, Method.PRACTICAL_UNIFORM)
    other, _ = evaluation._scores(angles, theta, EVALUATION_SEEDS[1], 512, Method.GUARDED)
    np.testing.assert_array_equal(left, right)
    assert np.any(left != other)
    assert (cost["shots"], cost["exact_settings"], cost["measurement_calls"]) == (2560, 0, 1)


def test_paired_intervals_use_seed_level_differences_and_preserve_ties():
    identical = evaluation.paired_interval([0.02] * 10)
    assert identical["ci95"] == pytest.approx([.02, .02])
    result = evaluation.paired_interval([0, .03, -.03, 0, 0])
    assert (result["positive"], result["negative"], result["ties"]) == (1, 1, 3)
    assert result["ci95"][0] < 0 < result["ci95"][1]
    with pytest.raises(ValueError, match="at least two"):
        evaluation.paired_interval([0.02])
