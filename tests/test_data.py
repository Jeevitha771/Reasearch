import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from foqfl import data
from foqfl.config import load_config
from foqfl.data_artifacts import prepare_artifacts
from foqfl.partitions import Partition, partition


@pytest.fixture(scope="module")
def source():
    return data.load_wdbc()


@pytest.fixture(scope="module")
def prepared(source):
    return data.preprocess(source, data.split_wdbc(source, 11))


def test_wdbc_audit_and_mapping(source):
    assert source.audit["raw_counts"] == {"malignant": 212, "benign": 357}
    assert source.audit["duplicate_id_groups"] is None
    assert source.audit["duplicate_feature_groups"] == 0
    assert source.audit["retained"] == 569
    raw = data.load_breast_cancer().target
    assert np.all(source.labels[raw == 0] == 1)
    assert np.all(source.labels[raw == 1] == -1)


@pytest.mark.parametrize("error", ["names", "counts"])
def test_rejects_changed_source(monkeypatch, error):
    raw = data.load_breast_cancer()
    if error == "names":
        raw.target_names = raw.target_names[::-1]
    else:
        raw.target[0] = 1 - raw.target[0]
    monkeypatch.setattr(data, "load_breast_cancer", lambda: raw)
    with pytest.raises(ValueError, match="WDBC"):
        data.load_wdbc()


def test_transitive_duplicates_and_conflicts():
    x = np.array([[0], [1], [1], [2], [2], [3], [4], [5]])
    y = np.array([1, 1, -1, 1, 1, -1, -1, 1])
    ids = ["a", "a", "b", "c", "d", "e", "e", None]
    kept, audit = data.audit_duplicates(x, y, ids)
    assert kept.tolist() == [3, 5, 7]
    assert audit["duplicate_id_groups"] == audit["duplicate_feature_groups"] == 2
    assert audit["excluded_conflicting_groups"] == [[0, 1, 2]]
    assert audit["excluded_repeats"] == [4, 6]


@pytest.mark.parametrize("seed", [11, 22, 33])
def test_stratification_and_conservation(source, seed):
    split = data.split_wdbc(source, seed)
    repeat = data.split_wdbc(source, seed)
    assert all(np.array_equal(getattr(split, k), getattr(repeat, k))
               for k in ("train", "validation", "test"))
    assert list(map(len, (split.train, split.validation, split.test))) == [398, 85, 86]
    combined = np.concatenate((split.train, split.validation, split.test))
    assert np.array_equal(np.sort(combined), source.eligible)
    assert np.sum(source.labels[split.train] == 1) == 148
    assert np.sum(source.labels[split.validation] == 1) == 32
    assert not np.array_equal(split.train, data.split_wdbc(source, seed + 1).train)


def test_no_held_out_fit_and_clipping(source, prepared):
    split = data.split_wdbc(source, 11)
    x = source.features.copy()
    x[split.validation] += 1e7
    x[split.test] = np.nan  # Any test transformation would fail.
    altered = data.preprocess(replace(source, features=x), split)
    assert altered.transform.metadata() == prepared.transform.metadata()
    assert np.array_equal(altered.train.angles, prepared.train.angles)
    assert np.all(np.abs(altered.validation.angles) <= np.pi)
    assert np.any(np.abs(altered.validation.angles) == np.pi)
    assert prepared.train.angles.shape == (398, 4)
    assert np.allclose(prepared.train.angles.min(axis=0), -np.pi)
    assert np.allclose(prepared.train.angles.max(axis=0), np.pi)
    with pytest.raises(ValueError, match="exactly once"):
        data.preprocess(source, replace(split, validation=split.train[:85]))


def test_constant_features_and_null_directions():
    x = np.ones((12, 6))
    assert np.all(data.AngleTransform.fit(x).transform(x * 10) == 0)
    x[:, 0] = np.arange(len(x))
    transform = data.AngleTransform.fit(x)
    assert np.all(transform.transform(x)[:, 1:] == 0)
    assert np.isfinite(transform.transform(x * 10)).all()


def test_proxy_subsets(prepared):
    subset = prepared.validation_subset(11, 20)
    repeat = prepared.validation_subset(11, 20)
    assert np.array_equal(subset.indices, repeat.indices)
    assert len(set(subset.indices)) == 20
    assert set(subset.indices) <= set(prepared.validation.indices)
    assert sum(subset.labels == 1) == 8
    proxy = prepared.validation_subset(11, 2, malignant_only=True, draw=3)
    assert len(set(proxy.indices)) == 2 and np.all(proxy.labels == 1)
    assert set(proxy.indices) <= set(prepared.validation.indices)
    with pytest.raises(ValueError, match="size"):
        prepared.validation_subset(11, 33, malignant_only=True)


@pytest.mark.parametrize("seed", [11, 22, 33])
@pytest.mark.parametrize("kind", list(Partition))
def test_hospitals(source, seed, kind):
    train = data.preprocess(source, data.split_wdbc(source, seed)).train
    allocation = partition(train, kind, seed)
    repeat = partition(train, kind, seed)
    sites = allocation.hospitals
    assert len(sites) == 3 and allocation.attempts == repeat.attempts
    assert np.array_equal(np.sort(np.concatenate([s.rows.indices for s in sites])),
                          np.sort(train.indices))
    assert sum(s.weight for s in sites) == pytest.approx(1.0)
    for site, again in zip(sites, repeat.hospitals):
        assert np.array_equal(site.rows.indices, again.rows.indices)
        assert np.array_equal(site.rows.labels, source.labels[site.rows.indices])
        assert len(site.rows.indices) >= 10
        assert site.weight == len(site.rows.indices) / len(train.labels)
    if kind == Partition.IID:
        assert sorted(len(s.rows.indices) for s in sites) == [132, 133, 133]
    elif kind == Partition.ONCOLOGY:
        assert sum(sites[0].rows.labels == 1) / sum(train.labels == 1) == pytest.approx(0.70, abs=0.01)
    else:
        assert any(len(np.unique(site.rows.labels)) == 1 for site in sites)


def test_minimum_and_retry_bound(prepared):
    with pytest.raises(ValueError, match="need at least"):
        partition(prepared.train, Partition.IID, 11, min_site_size=133)
    with pytest.raises(ValueError, match="after 1 attempts"):
        partition(prepared.train, Partition.DIRICHLET, 11, max_attempts=1)
    with pytest.raises(ValueError, match="alpha"):
        partition(prepared.train, Partition.DIRICHLET, 11, alpha=0)
    with pytest.raises(ValueError, match="oncology"):
        partition(prepared.train, Partition.ONCOLOGY, 11, clients=4, min_site_size=99)
    rebalanced = partition(prepared.train, Partition.ONCOLOGY, 11, min_site_size=120)
    assert all(len(s.rows.indices) >= 120 for s in rebalanced.hospitals)


def test_artifact_round_trip(tmp_path, prepared):
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "pilot.yaml")
    folder, = prepare_artifacts(config, tmp_path, seed=11)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["seed"] == 11 and manifest["run_id"] == folder.name
    transform = json.loads((folder / "transform.json").read_text())
    assert transform == prepared.transform.metadata()
    indices = json.loads((folder / "indices.json").read_text())
    assert indices["sealed_test"] == prepared.test_indices.tolist()
    assert indices["validation"] == prepared.validation.indices.tolist()
    assert indices["train"] == prepared.train.indices.tolist()
    with (folder / "distribution.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 9
    for row in rows:
        site = indices["hospitals"][row["partition"]][int(row["hospital"]) - 1]
        assert len(site) == int(row["n"]) == int(row["malignant"]) + int(row["benign"])
        assert float(row["p_i"]) == len(site) / len(indices["train"])
    with pytest.raises(FileExistsError):
        prepare_artifacts(config, tmp_path, seed=11)
