"""Audit saved three-output CTG ledgers and optional WDBC replay parity."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(folder):
    manifest = read(folder / "manifest.json")
    summary = read(folder / "summary.json")
    data = read(folder / "data-audit.json")
    assert manifest["run_id"] == folder.name and summary["status"] == "passed"
    assert manifest["test_sealed"] and len(manifest["readout_wires"]) == 3
    assert manifest["input_sha256"] == data["sha256"]
    assert data["raw_records"] == data["retained"] + data["incomplete_rows_removed"] + (
        data["same_label_duplicate_rows_removed"] + data["conflicting_rows_removed"]
    )
    assert sum(data["split_sizes"].values()) == data["retained"]
    assert data["transform_fit_rows"] == data["split_sizes"]["train"]
    if manifest["mode"] == "synthetic_fixture":
        payload = (folder / "synthetic_ctg.csv").read_bytes()
        assert sha256(payload).hexdigest() == data["sha256"] and manifest["real_evaluation"] == "pending"
    checks = summary["derivative_checks"]
    assert max(*checks["per_output_max_derivative_error"], checks["summed_loss_gradient_max_error"]) <= 2e-8
    total = 0
    for method, row in summary["arms"].items():
        shots, seen, counts = Counter(), set(), []
        budget = manifest["budgets"][method]
        for output in range(3):
            with (folder / f"{method}-output-{output}.jsonl").open(encoding="utf-8") as file:
                for line in file:
                    event = json.loads(line)
                    if event["kind"] == "DiscardRecord":
                        continue
                    ctx = event["context"]
                    assert ctx["output"] == output and ctx["method"] == method
                    cell = tuple(ctx[k] for k in ("output", "stage", "client", "example", "angle", "sign"))
                    assert cell not in seen and event["actual_shots"] == event["shots_per_repeat"]
                    assert 0 <= event["plus_counts"] <= event["actual_shots"]
                    seen.add(cell)
                    shots[ctx["stage"]] += event["actual_shots"]
                    if ctx["stage"] == "production":
                        counts.append(event["actual_shots"])
        assert counts == row["production_counts"] and len(counts) == budget["cells"] == 144
        assert min(counts) >= manifest["config"]["min_production_per_sign"]
        assert shots == Counter(row["actual_stage_shots"])
        assert shots["train_forward"] == budget["forward"] and shots["pilot"] == budget["pilots"]
        assert shots["validation_forward"] + shots["validation_shift"] == budget["direction"]
        assert shots["production"] == budget["production"]
        assert row["total_shots"] == sum(shots.values()) == manifest["config"]["total"]
        metrics = row["development_metrics"]
        assert sum(cls["support"] for cls in metrics["per_class"].values()) == data["validation_evaluation_size"]
        assert isclose(metrics["macro_f1"], sum(cls["f1"] for cls in metrics["per_class"].values()) / 3)
        assert metrics["pathological_ap"] == metrics["per_class"]["Pathological"]["average_precision"]
        total += row["total_shots"]
    assert total == summary["total_measured_shots"]
    print(f"Audited {len(summary['arms'])} CTG arms with 144 shifted cells each and {total:,} measured shots.")


def parity(old, new):
    def untimed(path):
        return json.loads(path.read_text(encoding="utf-8"),
                          object_hook=lambda obj: {k: v for k, v in obj.items() if "seconds" not in k})

    previous = {p.relative_to(old) for p in old.glob("seed-*/*/round-*.json")}
    current = {p.relative_to(new) for p in new.glob("seed-*/*/round-*.json")}
    assert previous == current and len(current) == 5
    previous_summary, current_summary = (untimed(folder / "summary.json") for folder in (old, new))
    assert previous_summary.pop("run_id") == old.name
    assert current_summary.pop("run_id") == new.name
    assert previous_summary == current_summary
    for name in sorted(current):
        assert untimed(old / name) == untimed(new / name), name
    print("All five WDBC checkpoints and the 4,000-shot summary reproduced apart from run ID and timings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--wdbc-parity", type=Path, nargs=2, metavar=("REFERENCE", "REPLAY"))
    args = parser.parse_args()
    audit(args.run)
    if args.wdbc_parity:
        parity(*args.wdbc_parity)
