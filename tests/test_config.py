from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from foqfl.config import Budget, Method, load_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def pilot():
    return load_config(CONFIGS / "pilot.yaml")


def test_pilot(pilot):
    assert (pilot.clients, pilot.batch_size, pilot.qubits, pilot.angles) == (3, 1, 4, 8)
    assert (pilot.rounds, pilot.seeds) == (30, (11, 22, 33))
    assert pilot.label_skew_alpha == pilot.learning_rate == 0.1
    assert pilot.direction_threshold == 1e-10
    assert pilot.shots_per_round == 2000
    for method in (Method.GUARDED, Method.UNIFORM_REFERENCE, Method.TRACE_REFERENCE):
        budget = pilot.budget(method)
        assert budget == Budget(48, 96, 128, 384, 1392)
        assert budget.reference(0) == (29,) * 48
    assert pilot.budget(Method.PRACTICAL_TRACE) == Budget(48, 96, 0, 384, 1520)
    assert pilot.budget(Method.PRACTICAL_UNIFORM) == Budget(48, 96, 0, 0, 1904)


def test_rotation_and_totals(pilot):
    for method in Method:
        budget = pilot.budget(method)
        for r in range(pilot.rounds):
            counts = budget.reference(r)
            assert len(counts) == budget.cells
            assert min(counts) >= 2 and max(counts) - min(counts) <= 1
            assert sum(counts) + budget.forward + budget.direction + budget.pilots == 2000
    practical = pilot.budget(Method.PRACTICAL_UNIFORM)
    assert Counter(practical.reference(0)) == {40: 32, 39: 16}
    assert {sum(row) for row in zip(*(practical.reference(r) for r in range(3)))} == {119}


def test_smoke():
    config = load_config(CONFIGS / "smoke.yaml")
    assert (config.rounds, config.seeds, config.shots_per_round) == (1, (11,), 800)
    assert config.budget(Method.GUARDED).reference(0) == (4,) * 48


def test_budget_recomputes(pilot):
    config = replace(pilot, batch_size=2, angles=4, proxy_examples=1)
    assert config.budget(Method.GUARDED) == Budget(48, 192, 40, 384, 1384)
    assert replace(pilot, shots_per_round=704).budget(Method.GUARDED).reference(0) == (2,) * 48
    with pytest.raises(ValueError, match="at least 704"):
        replace(pilot, shots_per_round=703)


@pytest.mark.parametrize("change", [
    {"clients": 0}, {"batch_size": -1}, {"angles": True}, {"rounds": 1.5},
    {"seeds": ()}, {"seeds": (1, 1)}, {"seeds": (-1,)}, {"seeds": (2**32,)},
    {"min_production_per_sign": 1}, {"learning_rate": float("nan")},
    {"direction_threshold": float("inf")}, {"label_skew_alpha": 0},
    {"pilot_shots_per_sign": "8"}, {"dataset": "unknown"},
])
def test_invalid_inputs(pilot, change):
    with pytest.raises(ValueError):
        replace(pilot, **change)


@pytest.mark.parametrize("content, message", [
    ("[]", "mapping"), ("clients: 1", "missing"), ("[", "invalid YAML"),
    ("clients: 1\nclients: 2", "duplicate"),
    ((CONFIGS / "pilot.yaml").read_text() + "\ntypo: 42", "unknown"),
])
def test_invalid_yaml(tmp_path, content, message):
    path = tmp_path / "invalid.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)
