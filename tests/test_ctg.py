import csv
from dataclasses import replace
from io import StringIO

import numpy as np
import pytest

from foqfl.config import Method
from foqfl.ctg import CTGConfig, METHODS
from foqfl.ctg_circuit import conditional_covariance, ctg_scopes, exact_outputs, per_class_metrics, targets
from foqfl.ctg_data import FEATURES, PATHOLOGICAL, load_ctg_csv, prepare_ctg, split_ctg, synthetic_ctg_csv
from foqfl.quantum import simulation_scope


@pytest.fixture
def fixture_csv(tmp_path):
    path = tmp_path / "synthetic.csv"
    path.write_bytes(synthetic_ctg_csv())
    return path


def test_synthetic_ctg_counts_missing_conflicts_and_feature_allowlist(fixture_csv):
    source = load_ctg_csv(fixture_csv)
    audit = source.audit
    assert source.features.shape == (134, len(FEATURES))
    assert audit["raw_records"] == 138 and audit["retained"] == 134
    assert audit["missing_by_field"]["LB"] == audit["incomplete_rows_removed"] == 1
    assert audit["duplicate_feature_groups"] == 2 and audit["same_label_duplicate_rows_removed"] == 1
    assert audit["conflicting_feature_groups"] == 1 and audit["conflicting_rows_removed"] == 2
    assert set(audit["excluded_columns"]) == {"patient_id", "FileName", "CLASS", "SUSP"}
    assert audit["grouping_column"] == "patient_id" and audit["retained_groups"] == 43
    rows = list(csv.reader(StringIO(fixture_csv.read_text())))
    for row in rows[1:]:
        row[rows[0].index("CLASS")] = "not a feature"
    rows.append(rows[3].copy())
    with fixture_csv.open("w", newline="") as file:
        csv.writer(file).writerows(rows)
    modified = load_ctg_csv(fixture_csv)
    assert modified.audit["same_label_duplicate_rows_removed"] == 2
    assert modified.audit["sha256"] != audit["sha256"]
    np.testing.assert_array_equal(modified.features, source.features)


def test_ctg_groups_disjoint_and_transform_reads_training_only(fixture_csv):
    data = load_ctg_csv(fixture_csv)
    split = split_ctg(data, 11)
    groups = [set(data.groups[p]) for p in (split.train, split.validation, split.test)]
    assert groups[0].isdisjoint(groups[1] | groups[2]) and groups[1].isdisjoint(groups[2])
    initial = prepare_ctg(data, split, 11)
    assert set(initial.proxy.labels) == {PATHOLOGICAL}
    assert set(data.groups[initial.proxy.indices]).isdisjoint(data.groups[initial.validation.indices])
    features = data.features.copy()
    features[split.validation] += 10000
    features[split.test] = np.nan
    poisoned = prepare_ctg(replace(data, features=features), split, 11)
    for left, right in zip(initial.hospitals, poisoned.hospitals, strict=True):
        np.testing.assert_array_equal(left.rows.angles, right.rows.angles)
    np.testing.assert_array_equal(poisoned.transform.scaler.mean_, data.features[split.train].mean(axis=0))
    assert poisoned.transform.pca.n_samples_ == len(split.train)
    assert poisoned.test_size == len(split.test)


def test_nsps_and_per_class_metrics_match_known_example():
    labels = [1, 1, 2, 2, 3, 3]
    np.testing.assert_array_equal(targets(labels)[[0, 2, 4]], 2 * np.eye(3) - 1)
    metrics = per_class_metrics(labels, [[.9, .3, .2], [.8, .1, .4], [.4, .6, .3],
                                         [.8, .5, .1], [.1, .2, .9], [.3, .3, .8]])
    assert metrics["pathological_ap"] == 1 and metrics["per_class"]["Suspect"]["recall"] == .5
    assert metrics["per_class"]["Normal"]["precision"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx((.8 + 2 / 3 + 1) / 3)
    assert metrics["confusion"] == [[2, 0, 0], [1, 1, 0], [0, 0, 2]]
    with pytest.raises(ValueError, match="NSP"):
        targets([1, 2, 4])


def test_output_covariance_sums_independent_shift_noise():
    scale = np.array([1., 4., 9.])[:, None, None, None]
    shifted = np.zeros((3, 1, 2, 2))
    shifted[1, 0, 1, :] = .5
    shifted[2, 0, 0, :] = 1.
    counts = np.asarray([10, 20, 30])[:, None, None, None] * np.ones((3, 1, 2, 2), dtype=int)
    covariance = conditional_covariance(scale, shifted, counts)
    np.testing.assert_allclose(covariance, np.diag([.6, 1.1]))

    rng = np.random.default_rng(14)
    means = 2 * rng.binomial(counts, (1 + shifted) / 2, size=(30000, *shifted.shape)) / counts - 1
    gradients = np.sum(np.sqrt(scale) * (means[..., 0:1] - means[..., 1:2]), axis=(1, 2))[..., 0]
    np.testing.assert_allclose(np.cov(gradients.T), covariance, atol=.025, rtol=0)


def test_budgets_are_separate_and_default_wdbc_readout_matches_wire_three():
    config = CTGConfig()
    plans = {method: config.budget(method) for method in METHODS}
    verified = plans[Method.GUARDED]
    assert verified == plans[Method.UNIFORM_REFERENCE]
    assert (verified.cells, verified.forward, verified.direction, verified.pilots, verified.production) == (
        144, 288, 384, 576, 752,
    )
    assert plans[Method.PRACTICAL_UNIFORM].production == 1712
    with pytest.raises(ValueError, match="needs at least 1536"):
        CTGConfig(total=1535).budget(Method.GUARDED)
    x = np.array([[.2, .5, -.3, .6], [-.4, -.1, .8, .1]])
    theta = np.linspace(-.6, .6, 8)
    with simulation_scope() as wdbc, ctg_scopes() as scopes:
        values = exact_outputs(scopes, x, theta)
        np.testing.assert_array_equal(wdbc.exact.f(x, theta), values[:, -1])
        assert np.unique(values, axis=1).shape[1] == 3
        assert wdbc.stats.diagnostic_settings == len(x)
        assert all(scope.stats.diagnostic_settings == len(x) for scope in scopes)
