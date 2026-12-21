"""Run the phase 07 fixed-state experiment from the isolated environment."""

import argparse
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from foqfl.config import Method, load_config
from foqfl.data import load_wdbc, preprocess, split_wdbc
from foqfl.fixed_states import CHECKPOINTS, evaluate_state, reference_states
from foqfl.partitions import Partition, partition
from foqfl.runs import code_version, reserve_folder


def paired_seed_summary(states, seed):
    summary = {}
    for method in Method:
        arms = [state["full_sampling"][method] for state in states]
        entry = {"mean_mse": float(np.mean([arm["mse"] for arm in arms]))}
        for baseline in (Method.UNIFORM_REFERENCE, Method.PRACTICAL_UNIFORM):
            differences = [
                arm["squared_errors"] - state["full_sampling"][baseline]["squared_errors"]
                for arm, state in zip(arms, states, strict=True)
            ]
            entry[f"mse_change_vs_{baseline.value}"] = float(np.mean(differences))
            entry[f"paired_mcse_vs_{baseline.value}"] = float(
                np.sqrt(sum(delta.var(ddof=1) / len(delta) for delta in differences)) / len(differences)
            )
        summary[method.value] = entry
    return {"seed": seed, "methods": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results/fixed-states"))
    parser.add_argument("--slice", action="store_true", help="time one checkpoint before the complete experiment")
    args = parser.parse_args()
    config = load_config(args.config)
    seeds = config.seeds[:1] if args.slice else config.seeds
    checkpoints = (0,) if args.slice else CHECKPOINTS
    repetitions, resamples = (2, 256) if args.slice else (30, 2000)
    if max(checkpoints) >= config.rounds:
        parser.error("the configured rounds must include all checkpoint indices")
    identity = {"experiment": "fixed_states", "partition": Partition.DIRICHLET.value, "config": asdict(config),
                "seeds": seeds, "checkpoints": checkpoints, "full_repeats": repetitions,
                "production_resamples": resamples, "code_version": code_version()}
    output = reserve_folder(args.results_dir, identity)
    print(f"Writing {output}", flush=True)
    manifest = {**identity, "run_id": output.name, "interpreter": sys.executable,
                "versions": {pkg: version(pkg) for pkg in ("numpy", "scipy", "scikit-learn", "pennylane", "cvxpy", "clarabel")}}
    with (output / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, allow_nan=False)

    started = perf_counter()
    source = load_wdbc()
    all_states, seed_pairs, reference_costs = [], [], {}
    statuses = Counter()
    counts = Counter()
    with (output / "decisions.jsonl").open("x", encoding="utf-8") as file:
        for seed in seeds:
            data = preprocess(source, split_wdbc(source, seed))
            hospitals = partition(data.train, Partition.DIRICHLET, seed, config.clients,
                                  alpha=config.label_skew_alpha).hospitals
            states, costs = reference_states(config, data, hospitals, seed, checkpoints)
            reference_costs[seed] = costs
            seed_states = []
            for index in checkpoints:
                state, rows = evaluate_state(
                    config, data, hospitals, states[index], seed, index, repetitions, resamples,
                )
                counts["exact_diagnostic_settings"] += state["exact_stats"]["diagnostic_settings"]
                for row in rows:
                    statuses[f"{row['method']}:{row['allocation']['status']}"] += 1
                    counts["initial_and_full_sampling_shots"] += row["total_shots"]
                    counts["allocation_cache_hits"] += int(row["cache_hit"])
                    if row["experiment"] == "fixed_decision":
                        counts["resampling_shots"] += row["resampling"]["actual_shots"]
                        counts["fixed_checks"] += 1
                        counts["failed_fixed_checks"] += int(not row["resampling"]["passed"])
                    if row["interval_audit"] is not None:
                        audit = row["interval_audit"]
                        counts["interval_families"] += 1
                        counts["probability_families_covered"] += int(audit["probability_family_covered"])
                        if audit["protected_family_covered"] is not None:
                            counts["protected_interval_families"] += 1
                            counts["protected_families_covered"] += int(audit["protected_family_covered"])
                        counts["box_bound_violations"] += int(audit["box_bound_violation"])
                        counts["covered_guard_violations"] += int(audit["covered_guard_violation"])
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                file.flush()
                seed_states.append(state)
                print(f"Seed {seed}, checkpoint {index}, {len(rows)} decisions, "
                      f"{state['total_elapsed_seconds']:.2f}s", flush=True)
            seed_pairs.append(paired_seed_summary(seed_states, seed))
            for state in seed_states:
                for arm in state["full_sampling"].values():
                    del arm["squared_errors"]
            all_states.extend(seed_states)
    counts["reference_trajectory_shots"] = sum(sum(costs) for costs in reference_costs.values())
    if counts["initial_and_full_sampling_shots"] != len(seeds) * len(checkpoints) * len(Method) * (repetitions + 1) * config.shots_per_round:
        raise RuntimeError("exported full-round shot totals do not reconcile")
    if counts["resampling_shots"] != len(seeds) * len(checkpoints) * resamples * sum(
        config.budget(method).production for method in Method
    ):
        raise RuntimeError("exported resampling shot totals do not reconcile")
    failed = any(counts[key] for key in ("failed_fixed_checks", "box_bound_violations", "covered_guard_violations"))
    result = {"status": "failed" if failed else "passed", "slice": args.slice, "counts": dict(counts),
              "statuses": dict(statuses), "reference_trajectory_shots_by_seed": reference_costs,
              "elapsed_seconds": perf_counter() - started, "paired_seed_summary": seed_pairs, "states": all_states}
    with (output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(f"Fixed-state checks {result['status']} in {result['elapsed_seconds']:.2f}s -> {output}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
