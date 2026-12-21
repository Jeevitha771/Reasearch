"""Reconcile the recorded simulated WDBC pilot and write aggregate release artifacts."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from math import isclose
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from foqfl.config import Method, load_config
from foqfl.fixed_states import CHECKPOINTS
from foqfl.pilot_audit import HARM_EPSILON, summarize_common_audit
from foqfl.training import FALLBACKS, _compare_endpoints, _summarize_arm

if __package__:
    from .report_training_pilot import audit_checkpoints
else:
    from report_training_pilot import audit_checkpoints


GUARD, MATCH, TRACE, PRACTICAL_TRACE, UNIFORM = Method
METRICS = ("average_precision", "malignant_recall", "macro_f1")
REPEATS = 30
RESAMPLES = 2000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stages(config, method):
    budget = config.budget(method)
    forward = config.proxy_examples * config.proxy_forward_shots if budget.direction else 0
    return dict(train_forward=budget.forward, validation_forward=forward,
                validation_shift=budget.direction - forward, pilot=budget.pilots,
                production=budget.production)


def check_budget(row, config, index):
    method = Method(row["method"])
    budget = config.budget(method)
    allocation = row["allocation"]
    shots = allocation["shots"]
    reference = list(budget.reference(index))
    check(row["actual_stage_shots"] == stages(config, method)
          and row["total_shots"] == sum(row["actual_stage_shots"].values()) == config.shots_per_round
          and len(shots) == budget.cells and sum(shots) == budget.production
          and all(type(n) is int and n >= config.min_production_per_sign for n in shots)
          and allocation["reference"] == reference, "stage or production budget mismatch")
    if method in (MATCH, UNIFORM) or allocation["status"] in (*FALLBACKS, "forced_uniform"):
        check(shots == reference, "expected reference counts")
    if method == GUARD:
        undefined = allocation["status"] == "undefined_direction"
        check(allocation["guard"]["passed"] is (None if undefined else True), "guard verdict mismatch")
        if allocation["status"] == "forced_uniform":
            check(allocation["reason"] == "equal_reference_positive_overlap", "unknown forced uniform")


def conflict(groups, method, baseline):
    counts = Counter(defined=0, lower_trace=0, higher_directional=0, both=0)
    for group in groups:
        row, ref = group[method], group[baseline]
        if row["estimated_direction"] is None:
            continue
        improve = row["exact_conditional_trace"] < ref["exact_conditional_trace"] - HARM_EPSILON
        harm = row["exact_directional_variance"] > ref["exact_directional_variance"] + HARM_EPSILON
        counts.update(defined=1, lower_trace=int(improve), higher_directional=int(harm),
                      both=int(improve and harm))
    return dict(counts)


def recover_mse(arm):
    # E||error||² = ||mean error||² + (n-1) sum_j SE(mean error_j)².
    value = sum(x*x for x in arm["bias"]) + (REPEATS - 1) * sum(x*x for x in arm["bias_standard_error"])
    check(isclose(value, arm["mse"], abs_tol=1e-14, rel_tol=1e-12), "state MSE mismatch")
    return value


def fixed_audit(folder, config, manifest):
    summary = read(folder / "summary.json")
    check((manifest["checkpoints"], manifest["full_repeats"], manifest["production_resamples"])
          == (list(CHECKPOINTS), REPEATS, RESAMPLES), "wrong fixed-state design")
    keys = set(product(config.seeds, CHECKPOINTS))
    states = {(s["seed"], s["checkpoint"]): s for s in summary["states"]}
    check(states.keys() == keys and len(states) == len(summary["states"]), "wrong shared states")
    counts = Counter()
    statuses = Counter()
    groups = defaultdict(dict)
    with (folder / "decisions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            method = Method(row["method"])
            repeat = row["replicate"]
            group = groups[row["seed"], row["checkpoint"], repeat]
            check(method not in group and row["experiment"] == ("full_sampling" if repeat else "fixed_decision"),
                  "duplicate or mislabelled decision")
            group[method] = row
            check_budget(row, config, row["checkpoint"])
            statuses[f"{method}:{row['allocation']['status']}"] += 1
            counts["initial_and_full_sampling_shots"] += row["total_shots"]
            counts["allocation_cache_hits"] += row["cache_hit"]
            if not repeat:
                mc = row["resampling"]
                check(mc["passed"] and mc["repeats"] == RESAMPLES
                      and mc["actual_shots"] == RESAMPLES * config.budget(method).production,
                      "fixed schedule check or resampling budget failed")
                counts["fixed_checks"] += 1
                counts["resampling_shots"] += mc["actual_shots"]
            audit = row["interval_audit"]
            if audit is not None:
                counts["interval_families"] += 1
                counts["probability_families_covered"] += audit["probability_family_covered"]
                if audit["protected_family_covered"] is not None:
                    counts["protected_interval_families"] += 1
                    counts["protected_families_covered"] += audit["protected_family_covered"]
                counts["box_bound_violations"] += audit["box_bound_violation"]
                counts["covered_guard_violations"] += audit["covered_guard_violation"]
    check(groups.keys() == set(product(config.seeds, CHECKPOINTS, range(REPEATS + 1))),
          "wrong decision groups")
    full = []
    for (_, _, repeat), group in groups.items():
        check(group.keys() == set(Method) and len({r["batch_digest"] for r in group.values()}) == 1
              and all(r["estimated_direction"] == group[GUARD]["estimated_direction"] for r in group.values()),
              "unpaired state")
        if repeat:
            full.append(group)
    counts["failed_fixed_checks"] = 0
    costs = summary["reference_trajectory_shots_by_seed"]
    check(costs == {str(s): [config.shots_per_round] * max(CHECKPOINTS) for s in config.seeds},
          "trajectory cost mismatch")
    counts["reference_trajectory_shots"] = sum(map(sum, costs.values()))
    counts["exact_diagnostic_settings"] = sum(s["exact_stats"]["diagnostic_settings"] for s in states.values())
    check(dict(counts) == summary["counts"] and dict(statuses) == summary["statuses"]
          and not counts["covered_guard_violations"] and not counts["box_bound_violations"],
          "fixed-state totals or guard checks failed")
    mse = {}
    pairs = summary["paired_seed_summary"]
    check([p["seed"] for p in pairs] == list(config.seeds), "wrong seed summary")
    for pair in pairs:
        seed = pair["seed"]
        values = {m: mean(recover_mse(states[seed, k]["full_sampling"][m]) for k in CHECKPOINTS)
                  for m in Method}
        for m in Method:
            arm = pair["methods"][m]
            check(isclose(values[m], arm["mean_mse"], rel_tol=1e-12), "seed MSE mismatch")
            for base in (MATCH, UNIFORM):
                check(isclose(values[m] - values[base], arm[f"mse_change_vs_{base}"], abs_tol=1e-14),
                      "paired MSE difference mismatch")
        mse[seed] = dict(means=values, guarded_minus={b: values[GUARD] - values[b] for b in (MATCH, UNIFORM)},
                         recorded_paired_mcse={b: pair["methods"][GUARD][f"paired_mcse_vs_{b}"]
                                               for b in (MATCH, UNIFORM)})
    comparisons = {f"{m}_vs_{b}": conflict(full, m, b)
                   for m, b in ((TRACE, MATCH), (GUARD, MATCH), (PRACTICAL_TRACE, UNIFORM), (GUARD, UNIFORM))}
    return dict(states=len(states), full_groups=len(full), counts=counts, mse_by_seed=mse,
                mean_mse={m: mean(v["means"][m] for v in mse.values()) for m in Method},
                guard_statuses=Counter(g[GUARD]["allocation"]["status"] for g in full),
                fixed_guard_statuses=Counter(g[GUARD]["allocation"]["status"] for k, g in groups.items() if not k[2]),
                oracle_seconds=sum(s["oracle_seconds"] for s in states.values()),
                elapsed_seconds=summary["elapsed_seconds"], variance_comparisons=comparisons)


def training_audit(folder, config, manifest, common):
    report = read(folder / "summary.json")
    check(report["status"] == "complete" and report["run_id"] == manifest["run_id"]
          and manifest["common_state_audit_id"] == common["run_id"]
          and manifest["evaluation_size"] == 60 and set(report["seeds"]) == set(map(str, config.seeds)),
          "wrong training scope")
    saved = dict(report["common_state_audit"])
    saved.pop("source")
    common.pop("source")
    check(saved == json.loads(json.dumps(common)), "training linked to different common audit")
    paths = {folder / f"seed-{s}" / m / f"round-{i:04d}.json"
             for s, m, i in product(config.seeds, Method, range(config.rounds))}
    check(paths == set(folder.glob("seed-*/*/round-*.json")), "wrong training checkpoint set")
    audit_checkpoints(folder, manifest, report)
    chain = sha256()
    endpoints, costs, statuses = {}, defaultdict(Counter), Counter()
    for seed in config.seeds:
        result = report["seeds"][str(seed)]
        check(set(result["arms"]) == set(Method) and
              [result[k] for k in ("validation_rows", "validation_malignant", "proxy_rows", "proxy_malignant")]
              == [60, 23, 25, 9], "wrong evaluation split or arms")
        arms = {}
        for m in Method:
            records = []
            for i in range(config.rounds):
                path = folder / f"seed-{seed}" / m / f"round-{i:04d}.json"
                raw = path.read_bytes()
                chain.update(sha256(raw).digest())
                record = json.loads(raw)
                row = record["round"]
                check_budget(row, config, i)
                if i == 0:
                    check(record["initial_validation"]["exact_settings"] == 60, "missing initial evaluation")
                if m == GUARD:
                    statuses[row["allocation"]["status"]] += 1
                    if seed == config.seeds[0] and i == 0:
                        a = row["allocation"]
                        example = dict(seed=seed, index=i, min_shots=min(a["shots"]), max_shots=max(a["shots"]),
                                       first_angle_counts=a["shots"][:2], worst_change=a["guard"]["worst_change"],
                                       trace_point=a["trace_point"], reference_trace_point=a["reference_trace_point"],
                                       after=record["validation"]["metrics"]["average_precision"],
                                       before=record["initial_validation"]["metrics"]["average_precision"])
                records.append(record)
            arm = arms[m] = _summarize_arm(records)
            check(arm == result["arms"][m], "training arm summary mismatch")
            for key in ("shots", "discarded_shots", "training_seconds", "validation_seconds",
                        "offline_validation_exact_settings", "offline_validation_device_batches",
                        "allocation_differs_from_own_uniform_reference"):
                costs[m][key] += arm[key]
        delta = _compare_endpoints(arms)
        check(delta == result["paired_endpoint_changes"], "training paired differences mismatch")
        endpoints[seed] = dict(metrics={m: {k: arms[m]["validation_curve"][-1][k] for k in METRICS}
                                        for m in Method}, guarded_minus=delta[GUARD])
    check(report["guarded_fallbacks"] == {k: statuses[k] for k in FALLBACKS}
          and report["guarded_forced_uniform"] == statuses["forced_uniform"]
          and report["guarded_rounds"] == sum(statuses.values())
          and report["guarded_differs_from_own_uniform_reference"]
          == costs[GUARD]["allocation_differs_from_own_uniform_reference"], "guard summary mismatch")
    return dict(checkpoints=len(paths), checkpoint_chain_sha256=chain.hexdigest(), costs=costs,
                guard_statuses=statuses, example=example, endpoints=endpoints,
                mean_endpoint={m: {k: mean(v["metrics"][m][k] for v in endpoints.values()) for k in METRICS}
                               for m in Method})


def plots(fixed, output):
    fig, ax = plt.subplots(figsize=(7.4, 3.35), layout="constrained")
    ax.axvline(0, color="#485565", lw=1)
    for i, (base, label, color, marker) in enumerate(((MATCH, "Matched uniform", "#146480", "o"),
                                                      (UNIFORM, "Practical uniform", "#B04422", "D"))):
        x = [v["guarded_minus"][base] for v in fixed["mse_by_seed"].values()]
        y = [j + (i - 0.5) * 0.31 for j in range(len(x))]
        ax.scatter(x, y, color=color, marker=marker, s=58, label=label)
        for value, pos in zip(x, y):
            ax.annotate(f"{value:+.5f}", (value, pos), xytext=(9 if i else -9, -4),
                        textcoords="offset points", ha="left" if i else "right", color=color)
    ax.set(yticks=range(3), yticklabels=[f"Seed {s}" for s in fixed["mse_by_seed"]],
           xlabel="Guarded minus uniform gradient MSE   (negative favors guarded)", xlim=(-.026, .012))
    ax.set_ylim(2.45, -.55)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=2, frameon=False)
    fig.suptitle("Simulated WDBC  |  Paired differences at shared states", fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(output / "paired-mse.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.65), layout="constrained", sharey=True)
    for ax, (key, title) in zip(axes, ((f"{TRACE}_vs_{MATCH}", "Matched trace"),
                                      (f"{GUARD}_vs_{MATCH}", "Guarded")), strict=True):
        c = fixed["variance_comparisons"][key]
        n, t, d, b = (c[k] for k in ("defined", "lower_trace", "higher_directional", "both"))
        for i, values in enumerate(((t-b, b), (n-d-t+b, d-b))):
            for j, count in enumerate(values):
                color = [["#C5E5E1", "#A53C21"], ["#EDF0F3", "#F7DBCB"]][i][j]
                ax.add_patch(plt.Rectangle((j-.494, i-.488), .988, .976, color=color))
                ax.text(j, i, str(count), fontsize=17, ha="center", va="center",
                        color="white" if color == "#A53C21" else "#17324A")
        ax.set(xticks=[0, 1], xticklabels=["No increase", "Higher"], yticks=[0, 1],
               yticklabels=["Lower trace", "Same or higher"], xlim=(-.5, 1.5), ylim=(1.5, -.5),
               title=title, xlabel="Protected variance")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(f"Simulated WDBC  |  Production variance vs matched uniform\n"
                 f"{n} defined repeats per method  ·  Dark red marks conflicting changes", fontsize=12)
    fig.savefig(output / "variance-conflict.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config_path = Path("configs/pilot.yaml")
    config = load_config(config_path)
    sources = {}
    for name, folder in (("fixed_states", args.fixed), ("wdbc_training_pilot", args.training)):
        manifest = read(folder / "manifest.json")
        check(manifest["experiment"] == name and manifest["partition"] == "dirichlet"
              and manifest["config"] == json.loads(json.dumps(asdict(config)))
              and folder.name == manifest["run_id"], "unexpected input manifest")
        sources[name] = {k: manifest[k] for k in ("run_id", "code_version", "versions")}
        sources[name]["sha256"] = {f.name: digest(f) for f in (folder / "summary.json", folder / "manifest.json")}
        if name == "fixed_states":
            sources[name]["sha256"]["decisions.jsonl"] = digest(folder / "decisions.jsonl")
            common = summarize_common_audit(folder, config)
            fixed = fixed_audit(folder, config, manifest)
        else:
            training = training_audit(folder, config, manifest, common)
    summary = dict(fixed=fixed, training=training, shots_per_round={m: stages(config, m) for m in Method})
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    plots(fixed, output)
    with (output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
    experiment = dict(scope="CPU simulation, WDBC development only", config=asdict(config),
                      partition="dirichlet", methods=list(Method), sources=sources, checkpoints=CHECKPOINTS,
                      full_repeats=REPEATS, production_resamples=RESAMPLES, variance_epsilon=HARM_EPSILON,
                      python=manifest["python_version"], evaluation_size=manifest["evaluation_size"],
                      score=manifest["score_rule"], matplotlib=version("matplotlib"),
                      inputs={str(p.as_posix()): digest(p) for p in (config_path, Path("uv.lock"))},
                      outputs={p.name: digest(p) for p in sorted(output.iterdir())})
    with (output / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(experiment, file, indent=2, allow_nan=False)
    print(f"Verified {fixed['states']} states, {fixed['full_groups']} full groups, "
          f"{fixed['counts']['fixed_checks']} fixed schedules -> {output}")


if __name__ == "__main__":
    main()
