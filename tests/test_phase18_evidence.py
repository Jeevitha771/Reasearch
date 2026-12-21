from math import comb
from types import SimpleNamespace

import pytest

from scripts.phase18_evidence import allocation_heatmap, batch_loss


def test_forward_loss_is_unbiased_for_signed_labels():
    n, p_plus = 4, 0.3
    config = SimpleNamespace(clients=2, batch_size=1)
    batches = [SimpleNamespace(labels=[1]), SimpleNamespace(labels=[-1])]
    weights = [0.25, 0.75]
    expected_loss = 0.0
    for plus in range(n + 1):
        record = {
            "round": {"weights": weights, "forward_positive_counts": [plus, plus]},
            "ledger": [
                {"context": {"stage": "train_forward", "client": site, "example": 0},
                 "actual_shots": n, "plus_counts": plus} for site in range(config.clients)
            ],
        }
        probability = comb(n, plus) * p_plus**plus * (1 - p_plus)**(n - plus)
        expected_loss += probability * batch_loss(record, batches, config)
    assert expected_loss == pytest.approx(2 * (weights[0]*(1 - p_plus)**2 + weights[1]*p_plus**2))


def test_heatmap_counts_actual_production_shots_across_shifts_and_batch_examples():
    config = SimpleNamespace(clients=1, batch_size=2, angles=2)
    scheduled = [2, 3, 4, 5, 6, 7, 8, 9]
    contexts = [(example, angle, sign) for example in range(2) for angle in range(2) for sign in (1, -1)]
    record = {
        "round": {"allocation": {"shots": scheduled}, "actual_stage_shots": {"production": sum(scheduled)}},
        "ledger": [
            {"context": {"stage": "production", "client": 0, "example": example, "angle": angle, "sign": sign},
             "actual_shots": shots}
            for (example, angle, sign), shots in zip(contexts, scheduled, strict=True)
        ] + [{"context": {"stage": "pilot", "client": 0, "angle": 1}, "actual_shots": 11}],
    }
    assert allocation_heatmap(record, config) == [[18, 26]]
    record["ledger"][0]["actual_shots"] = 9
    with pytest.raises(ValueError, match="disagrees with the production ledger"):
        allocation_heatmap(record, config)
