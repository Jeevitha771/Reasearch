"""Read-only audits of the locked panel and earlier fixed-state evidence."""

from collections import Counter, defaultdict
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np

from foqfl.config import Method, load_config
from foqfl.data import LabeledRows
from foqfl.evaluation import _audit_checkpoint, _batch_digests, _initial
from foqfl.evaluation_protocol import canonical_digest, digest, load_protocol, plan_config, planned_cells
from foqfl.training import FALLBACKS

if __package__:
    from .build_pilot_report import check, fixed_audit, read
    from .check_evaluation import audit as audit_lock
    from .package_pilot import MANIFEST_HASH
    from .reconstruct_results import reconstruct
else:
    from build_pilot_report import check, fixed_audit, read
    from check_evaluation import audit as audit_lock
    from package_pilot import MANIFEST_HASH
    from reconstruct_results import reconstruct


GUARDED = Method.GUARDED
MATCHED = Method.UNIFORM_REFERENCE
PRACTICAL = Method.PRACTICAL_UNIFORM
BASES = (PRACTICAL, MATCHED)
HARM_EPSILON = 1e-12
FIXED = Path("results/fixed-states/989acf6a500a96a47177b3d3")
PILOT = Path("results/pilot-report/107fcea5b4c4f8dd")
DEVELOPMENT = Path("results/training/107fcea5b4c4f8dd/80096ebdb661d471186d4c7d")
SPLITS = {
    11: Path("results/data/c23af14f0b95b59b4f58b7cc"),
    22: Path("results/data/9211614bb358ee3f99c8bc96"),
    33: Path("results/data/9caa1c74cb13acc7a06c5916"),
}


def _split_evidence(plan, manifest):
    indices, sites, hashes = {}, {}, {}
    for seed, root in SPLITS.items():
        meta, table, transform = (read(root / name) for name in ("manifest.json", "indices.json", "transform.json"))
        check(meta["seed"] == seed and transform["fit_split"] == "train"
              and transform["n_fit"] == len(table["train"]), "bad split receipt or transform fit scope")
        split = {k: table[k if k != "test" else "sealed_test"] for k in ("train", "validation", "test")}
        values = [set(rows) for rows in split.values()]
        check(all(len(set(rows)) == len(rows) for rows in split.values())
              and all(a.isdisjoint(b) for a, b in combinations(values, 2)), "split receipt overlaps")
        grouped = table["hospitals"]["dirichlet"]
        check(sorted(row for site in grouped for row in site) == sorted(split["train"]),
              "hospital rows do not partition training")
        indices[seed] = split
        # Only row identities are needed to reconstruct batch digests.
        sites[seed] = tuple(SimpleNamespace(rows=LabeledRows(np.array(site), np.empty((len(site), 0)),
                                                            np.zeros(len(site)))) for site in grouped)
        hashes[str(seed)] = {name: digest(root / name) for name in ("manifest.json", "indices.json", "transform.json")}
    seed = plan["split"]["split_seed"]
    anchor = indices[seed]
    check({k: canonical_digest(rows) for k, rows in anchor.items()} == manifest["split_digests"]
          and {k: len(rows) for k, rows in anchor.items()} == manifest["split_sizes"]
          and [len(s.rows.indices) for s in sites[seed]] == manifest["training_site_sizes"],
          "locked manifest differs from the archived cohort")
    held_out = set(anchor["test"])
    overlap = {str(s): {k: len(held_out.intersection(rows[k])) for k in ("train", "validation")}
               for s, rows in indices.items() if s != seed}
    return sites, {"split_seed": seed, "sizes": manifest["split_sizes"], "split_receipt_hashes": hashes,
                   "test_overlap_with_other_development_splits": overlap}


def _solver_record(row):
    method, a = row["method"], row["allocation"]
    status, solver, verdict = a["status"], a["solver"], a["solver_status"]
    if method in (MATCHED, PRACTICAL):
        check((status, solver, verdict) == ("uniform_reference", "none", "not_run"), "unexpected uniform solver")
    elif method in (Method.TRACE_REFERENCE, Method.PRACTICAL_TRACE):
        check((status, solver, verdict) == ("unguarded", "analytic", "optimal"), "unexpected trace solver")
    elif status == "guarded":
        check(solver in ("CLARABEL", "analytic") and verdict in ("optimal", "optimal_inaccurate"),
              "unverified guarded solver verdict")
    elif status in ("forced_uniform", "optimum_at_reference", *FALLBACKS):
        check(a["shots"] == a["reference"], "nonreference schedule on guard fallback")
        if status == "forced_uniform":
            check(solver == "theorem" and verdict == "optimal", "unverified uniform-overlap theorem case")
        elif status == "undefined_direction":
            check(solver == "none" and verdict == "not_run", "undefined direction unexpectedly ran solver")
    else:
        raise ValueError("unrecognized allocation status")
    return "/".join((method, status, solver, verdict))


def _frozen_training(panel, plan, manifest, sites):
    config = plan_config(plan)
    costs, solvers = defaultdict(Counter), Counter()
    cache = {seed: _batch_digests(config, sites, seed) for seed in config.seeds}
    shard = panel / "primary"
    seal = read(shard / "training-seal.json")
    expected_paths = set()
    for seed, method in planned_cells(plan):
        theta = _initial(config, seed)
        arm_status, arm_discarded, arm_seconds = Counter(), 0, 0.
        for index, batch in enumerate(cache[seed]):
            relative = f"training/seed-{seed}/{method}/round-{index:04d}.json"
            expected_paths.add(relative)
            record = read(shard / relative)
            theta = _audit_checkpoint(record, config, seed, method, index, theta, batch)
            row = record["round"]
            solvers[_solver_record(row)] += 1
            arm_status[row["allocation"]["status"]] += 1
            arm_discarded += row["discarded_shots"]
            arm_seconds += record["training_seconds"]
            costs[method].update(row["actual_stage_shots"])
        key = f"{seed}/{method}"
        check(seal["accounting"][key] == {
            "rounds": config.rounds, "shots": config.rounds * config.shots_per_round,
            "discarded_shots": arm_discarded, "statuses": dict(arm_status), "training_seconds": arm_seconds,
        }, "frozen accounting disagrees with checkpoints")
    check(expected_paths == set(seal["checkpoint_hashes"]) and manifest["training_site_sizes"] == [
        len(s.rows.indices) for s in sites
    ], "sealed paths or hospital sizes differ")
    return {"rounds": len(expected_paths), "stage_shots_by_method": costs, "solver_statuses": solvers}


def locked_inputs(panel):
    audit_lock(panel)
    plan = load_protocol(panel)
    shard = panel / "primary"
    manifest, lock, summary = (read(shard / name)
                               for name in ("run-manifest.json", "completion-lock.json", "summary.json"))
    sites, split = _split_evidence(plan, manifest)
    training = _frozen_training(panel, plan, manifest, sites[split["split_seed"]])
    source = plan["known_exploratory_results"]
    check(digest(DEVELOPMENT / "summary.json") == source["source_sha256"]
          and digest(PILOT / "summary.json") == source["phase_09_sha256"]
          and digest(PILOT / "manifest.json") == MANIFEST_HASH,
          "development artifact hash mismatch")
    primary = reconstruct(lambda name: Path(name).read_bytes(), panel.as_posix())
    test_rows = {str(seed): {
        method: {key: arm["metrics"][key] for key in ("average_precision", "malignant_recall", "macro_f1")}
        for method, arm in read(shard / "test-results" / f"seed-{seed}.json")["arms"].items()
    } for seed in plan["shards"]["primary"]["seeds"]}

    return {
        "summary": summary, "primary": primary, "metrics_by_seed": test_rows, "training": training,
        "split": split, "failure_attempts": lock["recorded_failed_attempts"],
        "protocol_sha256": lock["protocol_sha256"],
        "completion_lock_sha256": digest(shard / "completion-lock.json"),
        "round_budget": plan["training"]["budget_per_round_by_method"],
        "evaluation_shots_per_row": plan["evaluation"]["shots_per_row"],
    }, sites


def _true_changes(groups, seeds):
    metrics = {}
    for baseline in BASES:
        by_seed = {}
        for seed in seeds:
            pairs = [(left, right) for (s, _, _), group in groups.items() if s == seed
                     for left, right in [(group[GUARDED], group[baseline])]
                     if left["exact_directional_variance"] is not None]
            check(bool(pairs), "no defined directions for a seed")
            directed = [a["exact_directional_variance"] - b["exact_directional_variance"] for a, b in pairs]
            traces = [a["exact_conditional_trace"] - b["exact_conditional_trace"] for a, b in pairs]
            by_seed[seed] = {
                "guarded_variance": mean(a["exact_directional_variance"] for a, _ in pairs),
                "reference_variance": mean(b["exact_directional_variance"] for _, b in pairs),
                "mean_directional_change": mean(directed), "mean_trace_change": mean(traces),
                "direction_increases": sum(d > HARM_EPSILON for d in directed), "defined_pairs": len(pairs),
            }
        metrics[baseline] = {
            "by_seed": by_seed,
            **{k: mean(row[k] for row in by_seed.values()) for k in (
                "guarded_variance", "reference_variance", "mean_directional_change", "mean_trace_change",
            )},
            **{k: sum(row[k] for row in by_seed.values()) for k in ("direction_increases", "defined_pairs")},
        }
    return metrics


def common_inputs(sites):
    config = load_config(Path("configs/pilot.yaml"))
    anchors = read(PILOT / "manifest.json")["sources"]["fixed_states"]["sha256"]
    check(all(digest(FIXED / k) == v for k, v in anchors.items()), "phase-07 artifact hash mismatch")
    manifest, summary = (read(FIXED / name) for name in ("manifest.json", "summary.json"))
    report = fixed_audit(FIXED, config, manifest)
    cached_batches = {s: _batch_digests(config, sites[s], s) for s in config.seeds}
    states = defaultdict(dict)
    solver_statuses, discard_shots = Counter(), Counter()
    with (FIXED / "decisions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            key = (row["seed"], row["checkpoint"], row["replicate"])
            check(row["batch_digest"] == cached_batches[key[0]][key[1]], "fixed-state batch identity differs")
            solver_statuses[_solver_record(row)] += 1
            discard_shots[row["method"]] += row["discarded_shots"]
            if row["replicate"]:
                states[key][row["method"]] = row
    for group in states.values():
        for given, short in ((MATCHED, "matched_uniform"), (PRACTICAL, "practical_uniform")):
            ref = group[given]
            for row in group.values():
                check(isclose(row["exact_conditional_trace"] - ref["exact_conditional_trace"],
                              row[f"trace_change_vs_{short}"], abs_tol=HARM_EPSILON),
                      "recorded same-state trace difference disagrees")
                if ref["exact_directional_variance"] is not None:
                    actual = row["exact_directional_variance"] - ref["exact_directional_variance"]
                    check(isclose(actual, row[f"directional_change_vs_{short}"], abs_tol=HARM_EPSILON),
                          "recorded same-state directional difference disagrees")
    # Report both absolute squared error and a scale-free statistic for each seed.
    for seed, row in report["mse_by_seed"].items():
        energy = mean(sum(g*g for g in state["exact_minibatch_gradient"])
                      for state in summary["states"] if state["seed"] == seed)
        check(energy > 0, "cannot normalize MSE by a zero reference")
        row["reference_mean_gradient_energy"] = energy
        row["normalized_mse"] = {m: val / energy for m, val in row["means"].items()}
        row["mse_per_angle"] = {m: val / config.angles for m, val in row["means"].items()}
    report.update(
        directional=_true_changes(states, config.seeds),
        fixed_solver_statuses=solver_statuses, discarded_shots_by_method=discard_shots,
        source_hashes=anchors,
        normalized_mse={m: mean(row["normalized_mse"][m] for row in report["mse_by_seed"].values())
                        for m in Method},
        mse_per_angle={m: report["mean_mse"][m] / config.angles for m in Method},
    )
    return report
