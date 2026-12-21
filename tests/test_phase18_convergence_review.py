import numpy as np
import pytest

from scripts.phase18_convergence_review import contrast_statistics, extract


def test_extract_joins_each_method_by_seed_id():
    names = ("average_precision", "macro_f1", "malignant_recall")
    data = {
        "seeds": [11, 22], "rounds": 2,
        "loss": {"guarded_box": {"11": [.4, .3], "22": [.5, .2]},
                 "uniform_reference": {"22": [.6, .3], "11": [.5, .1]}},
        "validation": {
            "seeds": [5, 6], "rounds": 1,
            "metrics": {
                "guarded_box": {"5": {key: [.4, .5] for key in names}, "6": {key: [.4, .6] for key in names}},
                "uniform_reference": {"6": {key: [.4, .55] for key in names}, "5": {key: [.4, .45] for key in names}},
            },
        },
    }
    series = extract(data)
    np.testing.assert_array_equal(series["training_loss"]["uniform_reference"], [[.5, .1], [.6, .3]])
    np.testing.assert_array_equal(series["average_precision"]["uniform_reference"], [[.4, .45], [.4, .55]])


def test_contrasts_form_seed_differences_before_computing_band_and_summary():
    series = {
        "average_precision": {
            "guarded_box": np.array([[.4, .5], [.75, .75]]),
            "uniform_reference": np.array([[.4, .25], [.75, 1.0]]),
        },
    }
    rows, paired = contrast_statistics(series)
    stats = paired["average_precision"]["uniform_reference"]
    assert stats["mean"] == [0, 0]
    assert stats["lower"] == [0, -25]
    assert stats["upper"] == [0, 25]
    assert rows[0]["max_absolute_difference_of_mean_curves"] == 0
    assert rows[0]["mean_absolute_seed_round_difference"] == pytest.approx(12.5)
    assert rows[0]["max_absolute_seed_round_difference"] == pytest.approx(25)
    assert rows[0]["exact_ties_seed_rounds"] == 2
