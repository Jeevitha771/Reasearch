from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from foqfl.config import Method, load_config
from foqfl.sampling import ShotContext, ShotEstimate, Stage
from foqfl.stress import ANCHOR, SCENARIOS, conditional_break_even, plan_sweep
from foqfl.stress_noise import HIGH_NOISE, LOW_NOISE, READOUT_NOISE, SiteSampler, site_noise


PILOT = Path(__file__).resolve().parents[1] / "configs" / "pilot.yaml"


def test_plan_is_one_factor_with_exact_budgets_and_rounded_pilot_fractions():
    plan = plan_sweep(load_config(PILOT), tuple(SCENARIOS), (11, 22), 6)
    for name, item in plan.items():
        factors = asdict(ANCHOR)
        assert sum(factors[k] != item["scenario"][k] for k in factors) == int(name != "anchor")
        for method, rounds in item["budgets"].items():
            for row in rounds:
                assert sum(row[k] for k in ("forward", "direction", "pilots", "production")) == item["scenario"]["budget"]
                assert row["production"] >= 2 * row["cells"]
                if method == Method.PRACTICAL_UNIFORM:
                    assert row["direction"] == row["pilots"] == 0
        assert item["budgets"][Method.GUARDED] == item["budgets"][Method.UNIFORM_REFERENCE]
    stale = plan["refresh-five"]["budgets"][Method.GUARDED]
    assert [rounding["direction"] for rounding in stale] == [128, 0, 0, 0, 0, 128]
    assert [rounding["production"] for rounding in stale] == [1392, 1520, 1520, 1520, 1520, 1392]
    assert plan["five-sites"]["actual_pilot_fraction"] == .20
    assert plan["budget-1000"]["actual_pilot_fraction"] == .192
    assert plan["budget-20000"]["actual_pilot_fraction"] == .1992


def test_preflight_requires_two_refreshes_in_refresh_five_case():
    config = load_config(PILOT)
    with pytest.raises(ValueError, match="at least six"):
        plan_sweep(config, ("refresh-five",), (11,), 5)


def test_noise_assignment_reverses_training_prevalence_ranks():
    hospitals = [SimpleNamespace(rows=SimpleNamespace(labels=np.array(labels)))
                 for labels in ([1, 1], [1, -1], [-1, -1])]
    assert site_noise(hospitals, "aligned") == (HIGH_NOISE, LOW_NOISE, LOW_NOISE)
    assert site_noise(hospitals, "reversed") == (LOW_NOISE, LOW_NOISE, HIGH_NOISE)


def test_noise_router_restores_cell_order_and_audits_actual_counts():
    class FakeSampler:
        def __init__(self, high):
            self.high = high

        def measure(self, x, theta, shots, random, *, noise, contexts):
            assert noise == READOUT_NOISE
            assert len(x) == len(contexts)
            return ShotEstimate(shots if self.high else np.zeros(len(shots), dtype=int), shots)

    scopes = {
        LOW_NOISE: SimpleNamespace(new_sampler=lambda: FakeSampler(False)),
        HIGH_NOISE: SimpleNamespace(new_sampler=lambda: FakeSampler(True)),
    }
    sampler = SiteSampler(scopes, (LOW_NOISE, HIGH_NOISE, LOW_NOISE, HIGH_NOISE))
    contexts = tuple(ShotContext(Stage.TRAIN_FORWARD, "stress", 0, client) for client in range(4))
    measured = sampler.measure(np.zeros((4, 4)), np.zeros(8), [3, 5, 7, 9],
                               np.random.default_rng(11), noise=READOUT_NOISE, contexts=contexts)
    np.testing.assert_array_equal(measured.plus_counts, [0, 5, 0, 9])
    assert sampler.ledger.total_shots == 24
    assert [row.context.client for row in sampler.ledger.entries] == list(range(4))
    assert {row.request for row in sampler.ledger.entries} == {0}


def test_break_even_includes_measured_overhead_and_handles_zero_reference():
    assert conditional_break_even(.01, 1400, 600, .02) == 1300
    assert conditional_break_even(.02, 1400, 600, 0.) is None
