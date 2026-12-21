import numpy as np
import pytest

from foqfl.config import BaselineMethod, Budget, Method, load_config
from foqfl.data import load_wdbc, preprocess, split_wdbc
from foqfl.federated import measure_round
from foqfl.gradients import SharedResidual, ShiftSamples
from foqfl.partitions import Partition, partition
from foqfl.protection import laplace_trace_point, summarize_pilots
from foqfl.quantum import simulation_scope
from foqfl.sampling import ShotEstimate, Stage
from foqfl.scheduler import allocate


def _make_summary(plus_counts, shots, forward_plus, forward_shots=32, labels=None, weights=None):
    n_examples = len(forward_plus)
    if labels is None:
        labels = np.array([-1.0, 1.0, -1.0][:n_examples])
    if weights is None:
        weights = np.array([12, 229, 157], dtype=float) / 398.0
    client = np.arange(n_examples)
    residual = SharedResidual(ShotEstimate(np.asarray(forward_plus), np.full(n_examples, forward_shots)), labels)
    pilots = ShiftSamples(ShotEstimate(np.asarray(plus_counts).reshape(n_examples, 8, 2),
                                       np.asarray(shots).reshape(n_examples, 8, 2)), Stage.PILOT)
    return summarize_pilots(residual, pilots, client, weights, None)


def test_laplace_estimator_extreme_and_balanced_counts():
    m = 8
    plus = np.zeros((3, 8, 2), dtype=int)
    # Client 0: all negative (k=0), Client 1: balanced (k=4), Client 2: all positive (k=8)
    plus[0] = 0
    plus[1] = 4
    plus[2] = 8
    shots = np.full((3, 8, 2), m, dtype=int)
    # Nonzero residuals for all three clients
    fwd_plus = np.array([24, 8, 24])  # mean = [0.5, -0.5, 0.5], labels = [-1, 1, -1]
    summary = _make_summary(plus, shots, fwd_plus)
    # Naive plug-in trace collapses clients 0 and 2 to 0.
    assert np.all(summary.trace_point[:16] == 0.0)
    assert np.all(summary.trace_point[16:32] > 0.0)
    assert np.all(summary.trace_point[32:] == 0.0)

    reg = laplace_trace_point(summary)
    assert not reg.flags.writeable
    expected_extreme = 4.0 * (1.0 / 10.0) * (9.0 / 10.0)  # 0.36 for m=8
    expected_balanced = 4.0 * (5.0 / 10.0) * (5.0 / 10.0)  # 1.00 for m=8
    np.testing.assert_allclose(reg[:16], summary.gradient_scale_squared[:16] * expected_extreme, atol=1e-15)
    np.testing.assert_allclose(reg[16:32], summary.gradient_scale_squared[16:32] * expected_balanced, atol=1e-15)
    np.testing.assert_allclose(reg[32:], summary.gradient_scale_squared[32:] * expected_extreme, atol=1e-15)
    assert np.all(reg > 0.0)


def test_laplace_preserves_zero_residual_and_prevents_high_budget_pinning():
    m = 8
    plus = np.zeros((3, 8, 2), dtype=int)
    plus[0] = 0   # k=0, nonzero residual
    plus[0, 0, 0] = 4  # single balanced cell so naive trace does not hit all-zero uniform fallback
    plus[1] = 8   # k=8, nonzero residual
    plus[2] = 4   # k=4, zero residual
    shots = np.full((3, 8, 2), m, dtype=int)
    # Client 2 has forward mean = -1.0 == label (-1.0) => residual = 0
    fwd_plus = np.array([24, 8, 0])
    summary = _make_summary(plus, shots, fwd_plus)
    reg = laplace_trace_point(summary)
    assert np.all(reg[:32] > 0.0)
    assert np.all(reg[32:] == 0.0)

    # At large budget (19,392 shots), naive trace pins all 31 extreme-count cells of clients 0 & 1 to minimum=2.
    naive_alloc = allocate(summary.trace_point, 19392, minimum=2, mode="sqrt")
    assert np.sum(naive_alloc.shots[:32] == 2) == 31
    # Regularized trace gives strictly above-minimum shots to every nonzero-residual cell.
    reg_alloc = allocate(reg, 19392, minimum=2, mode="sqrt")
    assert np.all(reg_alloc.shots[:32] > 2)
    assert np.all(reg_alloc.shots[32:] == 2)
    assert int(reg_alloc.shots.sum()) == 19392


def test_budget_mapping_matches_trace_baselines():
    cfg = load_config("configs/pilot.yaml")
    assert cfg.budget(BaselineMethod.REGULARIZED_TRACE_REFERENCE) == cfg.budget(Method.TRACE_REFERENCE)
    assert cfg.budget(BaselineMethod.REGULARIZED_TRACE_REFERENCE) == Budget(48, 96, 128, 384, 1392)
    assert cfg.budget(BaselineMethod.PRACTICAL_REGULARIZED_TRACE) == cfg.budget(Method.PRACTICAL_TRACE)
    assert cfg.budget(BaselineMethod.PRACTICAL_REGULARIZED_TRACE) == Budget(48, 96, 0, 384, 1520)


def test_measure_round_accounting_matched_and_practical():
    cfg = load_config("configs/pilot.yaml")
    raw = load_wdbc()
    split = split_wdbc(raw, seed=11)
    data = preprocess(raw, split)
    hospitals = partition(data.train, Partition.DIRICHLET, seed=11, clients=cfg.clients,
                          alpha=cfg.label_skew_alpha).hospitals
    theta = np.zeros(cfg.angles)

    with simulation_scope() as scope:
        res_ref = measure_round(
            scope.sampled, cfg, data, hospitals, theta, cfg.seeds[0],
            BaselineMethod.REGULARIZED_TRACE_REFERENCE, round_index=0,
        )
        assert scope.stats.measurement_shots == cfg.shots_per_round
        assert scope.stats.diagnostic_settings == 0
    s_ref = res_ref.summary
    assert s_ref["method"] == "regularized_trace_reference"
    assert s_ref["discarded_shots"] == 128
    assert s_ref["actual_stage_shots"]["pilot"] == 384
    assert s_ref["actual_stage_shots"]["production"] == 1392
    assert s_ref["allocation"]["reason"] == "laplace_bounded_square_root"
    assert s_ref["direction"] is not None

    with simulation_scope() as scope:
        res_prac = measure_round(
            scope.sampled, cfg, data, hospitals, theta, cfg.seeds[0],
            BaselineMethod.PRACTICAL_REGULARIZED_TRACE, round_index=0,
        )
        assert scope.stats.measurement_shots == cfg.shots_per_round
        assert scope.stats.diagnostic_settings == 0
    s_prac = res_prac.summary
    assert s_prac["method"] == "practical_regularized_trace"
    assert s_prac["discarded_shots"] == 0
    assert s_prac["actual_stage_shots"]["pilot"] == 384
    assert s_prac["actual_stage_shots"]["validation_forward"] == 0
    assert s_prac["actual_stage_shots"]["validation_shift"] == 0
    assert s_prac["actual_stage_shots"]["production"] == 1520
    assert s_prac["allocation"]["reason"] == "laplace_bounded_square_root"
    assert s_prac["direction"] is None

    # Confirm naive trace remains completely unchanged.
    with simulation_scope() as scope:
        res_naive = measure_round(
            scope.sampled, cfg, data, hospitals, theta, cfg.seeds[0],
            Method.TRACE_REFERENCE, round_index=0,
        )
    assert res_naive.summary["allocation"]["reason"] == "bounded_square_root"
    assert res_naive.summary["discarded_shots"] == 128
    assert res_naive.summary["actual_stage_shots"]["production"] == 1392
