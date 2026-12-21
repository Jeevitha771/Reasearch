from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from foqfl.config import Method, load_config
from foqfl.data import load_wdbc, preprocess, split_wdbc
from foqfl.partitions import Partition, partition
from foqfl.training import _commit, _train_arm, validation_metrics, validation_pools


def test_metrics_use_continuous_scores_and_positive_ties():
    measured = validation_metrics([1, -1, 1, -1], [0.5, 0.5, 0.4, 0.1])
    assert measured["average_precision"] == pytest.approx(7 / 12)
    assert measured["malignant_recall"] == 0.5
    assert measured["macro_f1"] == 0.5
    assert measured["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert measured["score_ties_at_half"] == 2


def test_commit_publishes_complete_checkpoint_without_replacing_it(tmp_path):
    path = tmp_path / "checkpoint.json"
    _commit(path, {"round": 0})
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        _commit(path, {"round": 1})
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_round_resume_and_validation_never_use_sealed_features(tmp_path):
    config = replace(
        load_config(Path(__file__).resolve().parents[1] / "configs" / "pilot.yaml"),
        rounds=2, seeds=(11,),
    )
    source = load_wdbc()
    split = split_wdbc(source, 11)
    features = source.features.copy()
    features[split.test] = np.nan
    data = preprocess(replace(source, features=features), split)
    data, evaluation = validation_pools(data, config, 11)
    assert not np.intersect1d(evaluation.indices, data.validation.indices).size
    assert not np.intersect1d(evaluation.indices, split.test).size
    assert not np.intersect1d(data.validation.indices, split.test).size
    assert (len(evaluation.labels), len(data.validation.labels)) == (60, 25)
    hospitals = partition(data.train, Partition.DIRICHLET, 11, config.clients,
                          alpha=config.label_skew_alpha).hospitals
    theta = np.linspace(-0.2, 0.3, 8)
    run_args = (11, Method.GUARDED, config, data, evaluation, hospitals, theta)
    resumed = tmp_path / "r"
    _train_arm(resumed, *run_args, 1)
    checkpoint = resumed / "round-0000.json"
    before = checkpoint.read_bytes()
    # A crash may leave an unpublished temporary file. It is not a checkpoint.
    (resumed / ".pending-simulation").write_text("{", encoding="utf-8")
    records = _train_arm(resumed, *run_args, 2)
    uninterrupted = _train_arm(tmp_path / "u", *run_args, 2)
    assert checkpoint.read_bytes() == before
    for actual, expected in zip(records, uninterrupted, strict=True):
        assert actual["round"] == expected["round"]
        assert actual["ledger"] == expected["ledger"]
        assert actual["validation"]["metrics"] == expected["validation"]["metrics"]
        assert actual["validation"]["exact_settings"] == 60
    assert records[1]["round"]["theta_old"] == records[0]["round"]["theta_new"]
    assert records[0]["initial_validation"]["metrics"] == uninterrupted[0]["initial_validation"]["metrics"]
