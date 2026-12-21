"""Summarize the existing common-state audit for the training pilot."""

from dataclasses import asdict
import json
from pathlib import Path

from .config import Method, RunConfig


HARM_EPSILON = 1e-12


def summarize_common_audit(folder: Path, config: RunConfig) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (
        manifest["experiment"] != "fixed_states" or summary["status"] != "passed" or summary["slice"]
        or manifest["config"] != json.loads(json.dumps(asdict(config)))
        or tuple(manifest["seeds"]) != config.seeds
    ):
        raise ValueError("common-state audit must be a completed fixed-state experiment using the same config")
    by_group = {}
    with (folder / "decisions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["experiment"] != "full_sampling":
                continue
            key = (row["seed"], row["checkpoint"], row["replicate"])
            group = by_group.setdefault(key, {})
            method = Method(row["method"])
            if method in group:
                raise ValueError("duplicate method in common-state audit group")
            group[method] = row
    expected_keys = {
        (seed, checkpoint, repeat) for seed in config.seeds for checkpoint in manifest["checkpoints"]
        for repeat in range(1, manifest["full_repeats"] + 1)
    }
    if by_group.keys() != expected_keys:
        raise ValueError("incomplete common-state sampling groups")
    harm_keys = {
        "matched_trace_vs_matched_uniform": (Method.TRACE_REFERENCE, "directional_change_vs_matched_uniform"),
        "practical_trace_vs_practical_uniform": (Method.PRACTICAL_TRACE, "directional_change_vs_practical_uniform"),
    }
    harm_by_seed = {seed: {key: {"worsened": 0, "defined": 0} for key in harm_keys} for seed in config.seeds}
    changed_from_unguarded = changed_from_uniform = 0
    for (seed, _, _), group in by_group.items():
        if set(group) != set(Method) or len({row["batch_digest"] for row in group.values()}) != 1:
            raise ValueError("unpaired methods in common-state audit")
        guard = group[Method.GUARDED]["allocation"]
        trace = group[Method.TRACE_REFERENCE]["allocation"]
        changed_from_unguarded += int(guard["shots"] != trace["shots"])
        changed_from_uniform += int(guard["shots"] != guard["reference"])
        for key, (method, field) in harm_keys.items():
            change = group[method][field]
            if change is not None:
                harm_by_seed[seed][key]["defined"] += 1
                harm_by_seed[seed][key]["worsened"] += int(change > HARM_EPSILON)
    harm = {
        key: {field: sum(harm_by_seed[seed][key][field] for seed in config.seeds)
              for field in ("defined", "worsened")}
        for key in harm_keys
    }
    for comparison in harm.values():
        comparison["fraction"] = comparison["worsened"] / comparison["defined"] if comparison["defined"] else None
    paired_mse = [
        {"seed": entry["seed"], "guarded": entry["methods"]["guarded_box"]["mean_mse"],
         "practical_uniform": entry["methods"]["practical_uniform"]["mean_mse"],
         "difference": entry["methods"]["guarded_box"]["mse_change_vs_practical_uniform"]}
        for entry in summary["paired_seed_summary"]
    ]
    return {
        "source": str(folder), "run_id": manifest["run_id"],
        "scope": "phase_07_shared_states_with_original_validation_proxy",
        "harm_threshold": HARM_EPSILON, "harm": harm, "harm_by_seed": harm_by_seed,
        "all_in_mse_by_seed": paired_mse, "groups": len(by_group),
        "guard_changes_matched_trace_counts": changed_from_unguarded,
        "guard_differs_from_matched_uniform": changed_from_uniform,
    }
