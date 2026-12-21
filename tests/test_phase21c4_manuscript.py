"""Check the manuscript against archived summaries without accessing holdout data."""
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_table_ii_rounding_from_archived_summary():
    with (ROOT / "results/phase19-manuscript/sweep-methods.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    value = next(float(r["mse_mean"]) for r in rows
                 if r["budget"] == "2000" and r["method"] == "practical_trace")
    assert f"{value:.5f}" == "0.05403"
    tex = (ROOT / "results/phase21c4-manuscript/paper.tex").read_text(encoding="utf-8")
    assert "0.10774 & 0.05403" in tex


def test_certification_widths_and_circuit_evidence():
    summary = json.loads((ROOT / "results/phase21b1-cert-cost-audit/summary.json").read_text())
    widths = summary["ci_width_summary"]
    assert round(widths["prob_width_mean"], 3) == 0.830
    assert round(widths["var_width_mean"], 3) == 0.925
    audit = json.loads((ROOT / "docs/phases/21C4-circuit-audit.json").read_text())
    assert audit["shots"] == 0
    for row in audit["rows"]:
        if row["readout_wire"] in (1, 2, 3):
            assert row["max_gate_only_difference"] < 1e-10
        if row["readout_wire"] == 3 and row["depolarizing"] > 0:
            assert row["max_gate_and_noise_difference"] > 1e-5
