"""Summarize and plot audited Phase 19 results using whole-seed paired resampling."""

import csv
from io import StringIO

import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

from .build_manuscript import check
from .phase18_convergence_plots import MARKERS, handles
from .phase18_plots import INK, STYLE, WIDE, plt
from .phase19_sweep import BUDGETS, GUARD, MATCHED, METHODS, PRACTICAL, REPEATS


BOOTSTRAP_SEED = 19019
BOOTSTRAP_REPLICATES = 20_000
METRICS = ("mse", "conditional_mse", "directional_variance", "runtime_ms")
BASELINES = tuple(m for m in STYLE if m != GUARD)


def interval(values, draws):
    array = np.asarray(values, dtype=float)
    check(array.shape == (draws.shape[1],) and np.isfinite(array).all(), "incomplete seed blocks")
    low, high = np.quantile(array[draws].mean(axis=1), [.025, .975])
    return {"mean": float(array.mean()), "low": float(low), "high": float(high)}


def rates(values):
    defined = [value for value in values if value is not None]
    return {"events": sum(map(bool, defined)), "eligible": len(defined),
            "rate": sum(map(bool, defined))/len(defined) if defined else None}


def summarize(manifest, verified):
    rows = verified["rows"]
    seeds = list(manifest["fixed_config"]["seeds"])
    states = len(manifest["anchors"]) // len(seeds)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(seeds), size=(BOOTSTRAP_REPLICATES, len(seeds)))
    output = {}
    for budget in BUDGETS:
        at_budget = [row for row in rows if row["budget"] == budget]
        keys = {(r["seed"], r["checkpoint"], r["repeat"], r["method"]) for r in at_budget}
        check(len(keys) == len(at_budget) == len(seeds)*states*REPEATS*len(METHODS), "incomplete paired sweep")
        blocks = {}
        stats = {}
        for method in METHODS:
            arm = [r for r in at_budget if r["method"] == method]
            by_seed = {seed: [r for r in arm if r["seed"] == seed] for seed in seeds}
            # Median per seed limits the influence of simulator startup and timing jitter.
            seed_values = {metric: [
                float(np.median([row["runtime_seconds"]*1000 for row in group]))
                if metric == "runtime_ms" else
                float(np.mean([row[metric] for row in group if row[metric] is not None]))
                for group in by_seed.values()
            ] for metric in METRICS}
            blocks[method] = seed_values
            coverage = [r["interval_audit"] for r in arm if r["interval_audit"] is not None
                        and r["interval_audit"]["protected_family_covered"] is not None]
            covered = [r for r in coverage if r["protected_family_covered"]]
            stages = {key: sum(row["stages"][key] for row in arm) for key in arm[0]["stages"]}
            stats[method] = {
                "metrics": {metric: interval(values, draws) for metric, values in seed_values.items()},
                "seed_values": seed_values, "measured_rounds": len(arm),
                "fallback": rates(r["fallback"] for r in arm),
                "forced_uniform": rates(r["allocation_status"] == "forced_uniform" for r in arm),
                "at_reference": rates(r["at_reference"] for r in arm),
                "increases_vs_matched_uniform": rates(r[f"increase_vs_{MATCHED.value}"] for r in arm),
                "increases_vs_practical_uniform": rates(r[f"increase_vs_{PRACTICAL.value}"] for r in arm),
                "guard_coefficient_coverage": rates(r["protected_family_covered"] for r in coverage),
                "covered_certificate_violations": rates(r["covered_guard_violation"] for r in covered),
                "box_bound_violations": rates(r["box_bound_violation"] for r in covered),
                "stages": stages, "shots": sum(stages.values()),
                "discarded_shots": sum(r["discarded_shots"] for r in arm),
                "runtime_ms_pooled_median": float(np.median([r["runtime_seconds"]*1000 for r in arm])),
            }
        differences = {}
        for baseline in BASELINES:
            differences[baseline] = {
                metric: interval(np.asarray(blocks[GUARD][metric])-blocks[baseline][metric], draws)
                for metric in METRICS
            }
        output[str(budget)] = {"methods": stats, "guarded_minus_baseline": differences}
    return {
        "seed_order": seeds, "states_per_seed": states, "repeats": manifest["repeats"], "budgets": list(BUDGETS),
        "pointwise_bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES,
                                "level": 0.95, "unit": "whole seed with all states and repeats"},
        "runtime_estimator": "mean of per-seed median round times",
        "accounting": verified["accounting"], "by_budget": output,
    }


def rows_for_csv(summary):
    table = []
    for budget in BUDGETS:
        for method, row in summary["by_budget"][str(budget)]["methods"].items():
            flat = {"budget": budget, "method": method, "rounds": row["measured_rounds"], "shots": row["shots"],
                    "discarded_shots": row["discarded_shots"],
                    "production_per_round": row["stages"]["production"]/row["measured_rounds"]}
            for name, values in row["metrics"].items():
                flat.update({f"{name}_{field}": value for field, value in values.items()})
            for name in ("increases_vs_matched_uniform", "increases_vs_practical_uniform",
                         "fallback", "forced_uniform", "at_reference", "guard_coefficient_coverage",
                         "covered_certificate_violations", "box_bound_violations"):
                flat.update({f"{name}_{field}": value for field, value in row[name].items()})
            table.append(flat)
    return table


def csv_bytes(rows):
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def series(summary, group, method, metric):
    results = [summary["by_budget"][str(budget)][group][method] for budget in BUDGETS]
    stats = [(row["metrics"] if group == "methods" else row)[metric] for row in results]
    return tuple(np.array([row[key] for row in stats]) for key in ("mean", "low", "high"))


def budget_axis(ax, budgets=BUDGETS):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(budgets))
    ax.set_xticklabels([f"{b//1000}k" for b in budgets])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(.88*budgets[0], 1.14*budgets[-1])
    ax.grid(axis="y", alpha=.8)


def path(ax, y, method, *, band=None, budgets=BUDGETS):
    label, color, style = STYLE[method]
    if band is not None:
        ax.fill_between(budgets, *band, color=color, alpha=.095, lw=0)
    ax.plot(budgets, y, label=label, color=color, ls=style, marker=MARKERS[method],
            ms=3.5, mfc="white", mew=.85, lw=1.15)


def performance(summary):
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.42), layout="constrained")
    measures = (("mse", "Summed gradient MSE"), ("directional_variance", "Protected variance"),
                ("runtime_ms", "Simulator time (ms)"))
    for ax, (metric, title) in zip(axes, measures, strict=True):
        for method in STYLE:
            value, low, high = series(summary, "methods", method, metric)
            path(ax, value, method, band=(low, high))
        ax.set(title=title, xlabel="Total shots per round", yscale="log")
        budget_axis(ax)
    fig.legend(handles=handles(STYLE), loc="outside lower center", ncols=5, columnspacing=1)
    return fig


def differences(summary):
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.35), layout="constrained")
    for ax, (metric, title) in zip(axes[:2], (("mse", "Summed gradient MSE"),
                                             ("directional_variance", "Protected variance")), strict=True):
        ax.axhline(0, color=INK, ls="--", lw=.8)
        for method in BASELINES:
            value, low, high = series(summary, "guarded_minus_baseline", method, metric)
            path(ax, value, method, band=(low, high))
        ax.set(title=title, xlabel="Total shots per round", ylabel="Guarded − baseline")
        budget_axis(ax)
    zoom = axes[2]
    zoom.axhline(0, color=INK, ls="--", lw=.8)
    value, low, high = series(summary, "guarded_minus_baseline", PRACTICAL, "mse")
    path(zoom, value[1:]*1e3, PRACTICAL, band=(low[1:]*1e3, high[1:]*1e3), budgets=BUDGETS[1:])
    zoom.set(title="Practical MSE zoom", xlabel="Total shots per round", ylabel=r"Difference ($10^{-3}$)")
    budget_axis(zoom, BUDGETS[1:])
    fig.legend(handles=handles(BASELINES), loc="outside lower center", ncols=4, columnspacing=1)
    return fig


def risk(summary):
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.72), layout="constrained")
    for ax, key, title in zip(axes[:2], ("increases_vs_matched_uniform", "increases_vs_practical_uniform"),
                              ("Versus matched uniform", "Versus practical uniform"), strict=True):
        for method in STYLE:
            path(ax, [100*summary["by_budget"][str(b)]["methods"][method][key]["rate"] for b in BUDGETS], method)
        ax.set(title=title, xlabel="Total shots per round", ylim=(-3, 103))
        budget_axis(ax)
    axes[0].set_ylabel("Directional increases (%)")
    ax = axes[2]
    rows = [summary["by_budget"][str(b)]["methods"][GUARD] for b in BUDGETS]
    for key, label, color, marker in (
        ("at_reference", "Reference returned", "#1E5BA6", "o"),
        ("forced_uniform", "Forced uniform", "#546478", "s"),
        ("fallback", "Fallback", "#A65318", "D"),
    ):
        ax.plot(BUDGETS, [100*r[key]["rate"] for r in rows], color=color, label=label,
                marker=marker, ms=3.5, mfc="white", lw=1.15)
    limit = max(1.0, 130*max(r["at_reference"]["rate"] for r in rows))
    ax.set(title="Guarded scheduler", xlabel="Total shots per round", ylabel="Rounds (%)", ylim=(-.03*limit, limit))
    budget_axis(ax)
    ax.legend(loc="upper right", fontsize=7.1, labelspacing=.3)
    fig.legend(handles=handles(STYLE), loc="outside lower center", ncols=5, columnspacing=1)
    return fig
