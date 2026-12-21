from pathlib import Path
from zipfile import ZipFile

import pytest

from foqfl.config import Method, load_config
from scripts.build_pilot_report import check_budget, conflict, recover_mse, stages
from scripts.package_pilot import FILES, create, verify


def test_recover_mse_from_mean_and_standard_errors():
    # 30 repeats split evenly between errors [1, 0] and [3, 0].
    arm = dict(bias=[2, 0], bias_standard_error=[1 / 29**0.5, 0], mse=5)
    assert recover_mse(arm) == pytest.approx(5)
    with pytest.raises(ValueError, match="MSE"):
        recover_mse({**arm, "mse": 4})


def test_conflict_excludes_undefined_and_counts_joint_event():
    def row(trace, variance):
        return dict(exact_conditional_trace=trace, exact_directional_variance=variance,
                    estimated_direction=None if variance is None else [1, 0])
    groups = [{"a": row(1, v), "b": row(2, 0.2)} for v in (None, 0.5, 0.2, 0.2 + 1e-14)]
    assert conflict(groups, "a", "b") == dict(defined=3, lower_trace=3, higher_directional=1, both=1)


def test_same_total_cannot_hide_incorrect_overhead():
    config = load_config(Path(__file__).resolve().parents[1] / "configs/pilot.yaml")
    method = Method.UNIFORM_REFERENCE
    counts = list(config.budget(method).reference(0))
    actual = stages(config, method)
    row = dict(method=method, actual_stage_shots=actual, total_shots=config.shots_per_round,
               allocation=dict(shots=counts, reference=counts, status="uniform_reference"))
    check_budget(row, config, 0)
    actual["pilot"] -= 1
    actual["validation_forward"] += 1
    with pytest.raises(ValueError, match="budget"):
        check_budget(row, config, 0)


def test_archive_is_reproducible_exclusive_and_rejects_extras(tmp_path):
    files = {name: name.encode() for name in FILES}
    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    create(a, files)
    create(b, files)
    verify(a, files)
    assert a.read_bytes() == b.read_bytes()
    with pytest.raises(FileExistsError):
        create(a, files)
    with ZipFile(b, "a") as archive:
        archive.writestr("extra.log", "unexpected")
    with pytest.raises(ValueError, match="members"):
        verify(b, files)
