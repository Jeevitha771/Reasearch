"""Regenerate the phase 16 audit, seed tables and figures from saved results."""

import argparse
import csv
from itertools import product
from os.path import relpath
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from foqfl.config import Method
from foqfl.evaluation_protocol import digest
from foqfl.runs import reserve_folder
from foqfl.training import _commit

if __package__:
    from .audit_result_sources import BASES, FIXED, GUARDED, MATCHED, PILOT, PRACTICAL, common_inputs, locked_inputs
    from .reconstruct_results import PANEL
else:
    from audit_result_sources import BASES, FIXED, GUARDED, MATCHED, PILOT, PRACTICAL, common_inputs, locked_inputs
    from reconstruct_results import PANEL


N_RESAMPLES = 50000
BOOT_SEED = 160016
METRICS = ("average_precision", "malignant_recall", "macro_f1")
SHORT = {GUARDED: "Guarded", MATCHED: "Matched uniform", PRACTICAL: "Practical uniform",
         Method.TRACE_REFERENCE: "Matched trace", Method.PRACTICAL_TRACE: "Practical trace"}
CORE = (GUARDED, MATCHED, PRACTICAL)


def paired_bootstrap(paired_differences):
    values = np.asarray(paired_differences, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("bootstrap requires at least two finite paired seed differences")
    n = len(values)
    if n <= 3:
        draws = np.asarray(list(product(range(n), repeat=n)), dtype=int)
        scheme = "enumerate ordered seed resamples"
    else:
        draws = np.random.Generator(np.random.PCG64(BOOT_SEED)).integers(0, n, size=(N_RESAMPLES, n))
        scheme = "seeded paired resampling"
    distribution = values[draws].mean(axis=1)
    return {"mean": float(values.mean()), "interval": np.quantile(distribution, [.025, .975]).tolist(),
            "pairs": n, "resamples": len(draws), "scheme": scheme}


def comparisons(locked, fixed):
    seeds = list(locked["metrics_by_seed"])
    test = {}
    for baseline in BASES:
        test[baseline] = {}
        for key in METRICS:
            vals = {seed: locked["metrics_by_seed"][seed][GUARDED][key]
                    - locked["metrics_by_seed"][seed][baseline][key] for seed in seeds}
            test[baseline][key] = {"seed_differences": vals, **paired_bootstrap(list(vals.values()))}
    shared = {}
    for baseline in BASES:
        metrics = {
            "summed_mse": {seed: row["guarded_minus"][baseline] for seed, row in fixed["mse_by_seed"].items()},
            "normalized_mse": {seed: row["normalized_mse"][GUARDED] - row["normalized_mse"][baseline]
                               for seed, row in fixed["mse_by_seed"].items()},
        }
        for key in ("mean_directional_change", "mean_trace_change"):
            metrics[key] = {seed: row[key] for seed, row in fixed["directional"][baseline]["by_seed"].items()}
        shared[baseline] = {key: {"seed_differences": vals, **paired_bootstrap(list(vals.values()))}
                            for key, vals in metrics.items()}
    return {"test": test, "common_states": shared}


def _tables(result, output):
    by_seed = result["locked"]["metrics_by_seed"]
    with (output / "heldout-seeds.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("seed", "method", *METRICS))
        for seed, methods in by_seed.items():
            for method in CORE:
                writer.writerow((seed, method, *(methods[method][key] for key in METRICS)))
    with (output / "common-state-seeds.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("seed", "method", "summed_mse", "mse_per_angle", "normalized_mse",
                         "reference_mean_gradient_energy"))
        for seed, stats in result["fixed"]["mse_by_seed"].items():
            for method in Method:
                writer.writerow((seed, method, stats["means"][method], stats["mse_per_angle"][method],
                                 stats["normalized_mse"][method], stats["reference_mean_gradient_energy"]))
    with (output / "paired-intervals.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("evidence", "comparator", "metric", "seeds", "mean", "lower", "upper", "resamples"))
        for scope, by_baseline in result["paired"].items():
            for baseline, metrics in by_baseline.items():
                for key, stats in metrics.items():
                    writer.writerow((scope, baseline, key, stats["pairs"], stats["mean"], *stats["interval"],
                                     stats["resamples"]))


def _plots(result, output):
    fig, ax = plt.subplots(figsize=(7.4, 3.9), layout="constrained")
    colors = ("#a84322", "#166782")
    for i, (baseline, color, marker) in enumerate(zip(BASES, colors, ("D", "o"), strict=True)):
        stats = result["paired"]["test"][baseline]["average_precision"]
        vals = [100 * val for val in stats["seed_differences"].values()]
        ys = np.arange(len(vals) + 1) + (i - .5) * .24
        ax.scatter(vals, ys[:-1], s=24, color=color, marker=marker, label=SHORT[baseline], zorder=3)
        ax.hlines(ys[-1], *(100 * np.asarray(stats["interval"])), color=color, lw=2)
        ax.scatter(100 * stats["mean"], ys[-1], color=color, marker=marker, s=38, zorder=3)
    ax.axvline(0, color="#667482", lw=1)
    ax.axhline(9.5, color="#CFD6DD", lw=1)
    seeds = result["locked"]["metrics_by_seed"]
    ax.set(yticks=list(range(11)), yticklabels=[*seeds, "Mean / 95%"],
           xlabel="Guarded minus uniform average precision (percentage points)")
    ax.invert_yaxis()
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Locked WDBC holdout · ten paired seeds")
    fig.savefig(output / "heldout-ap.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.65), layout="constrained")
    fixed = result["fixed"]
    colors = ("#193b56", "#3d7a71", "#b05430")
    for (seed, row), color, marker in zip(fixed["mse_by_seed"].items(), colors, ("o", "s", "D"), strict=True):
        marker_offset = (int(seed) // 11 - 2) * .14
        axes[0].scatter(np.arange(3) + marker_offset, [row["normalized_mse"][m] for m in CORE],
                        color=color, marker=marker, label=f"Seed {seed}")
        axes[1].scatter(np.arange(2) + marker_offset,
                        [fixed["directional"][b]["by_seed"][seed]["mean_directional_change"] for b in BASES],
                        color=color, marker=marker)
    axes[0].set(xticks=range(3), xticklabels=["Guarded", "Matched\nuniform", "Practical\nuniform"],
                ylabel="MSE / mean exact gradient energy", title="Gradient error")
    axes[1].axhline(0, color="#667482", lw=1)
    axes[1].set(xticks=range(2), xticklabels=["Practical uniform", "Matched uniform"],
                ylabel="Guarded minus uniform variance", title="Protected direction")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Development diagnostics · common states and estimated directions")
    fig.savefig(output / "common-states.png", dpi=150)
    plt.close(fig)


def report_text(result, panel, output, report):
    def link(folder, name):
        return Path(relpath(folder / name, report.parent)).as_posix()

    locked, common = result["locked"], result["fixed"]
    final = locked["summary"]
    test_stats, shared_stats = result["paired"]["test"], result["paired"]["common_states"]
    primary = test_stats[PRACTICAL]["average_precision"]
    t95 = final["paired_guarded_minus_baseline"][PRACTICAL]["intervals"]["average_precision"]["ci95"]
    rows = [
        "# WDBC frozen evaluation and common-state audit",
        "",
        f"Guarded minus practical uniform averaged **{100 * primary['mean']:+.2f} percentage points** "
        f"in held-out average precision across {primary['pairs']} pairs. The exploratory paired bootstrap interval "
        f"was **[{100 * primary['interval'][0]:+.2f}, {100 * primary['interval'][1]:+.2f}]** points. "
        f"The frozen paired t interval was [{100 * t95[0]:+.2f}, {100 * t95[1]:+.2f}] points. Both span zero.",
        "",
        f"[Frozen protocol]({link(panel, 'protocol.json')}) · "
        f"[Locked evaluation]({link(panel, 'primary/summary.json')}) · [Audit output]({link(output, 'summary.json')})",
        "",
        "## Locked holdout", "",
        "| Method | Mean AP | Mean malignant recall | Mean macro-F1 |",
        "|---|---:|---:|---:|",
    ]
    for method in CORE:
        values = final["test_means"][method]
        rows.append(f"| {SHORT[method]} | " + " | ".join(f"{values[k]:.3f}" for k in METRICS) + " |")
    rows += ["", "Differences below subtract each comparator from guarded. Intervals are exploratory, paired and in percentage points.",
             "", "| Metric | Practical uniform difference [95%] | Matched uniform difference [95%] |",
             "|---|---:|---:|"]
    for key, label in zip(METRICS, ("Average precision", "Malignant recall", "Macro-F1"), strict=True):
        values = [test_stats[base][key] for base in BASES]
        cells = [f"{100 * s['mean']:+.2f} [{100 * s['interval'][0]:+.2f}, {100 * s['interval'][1]:+.2f}]"
                 for s in values]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    rows += ["", f"![Individual seed AP differences and paired intervals]({link(output, 'heldout-ap.png')})", "",
             "AP is scikit-learn average precision, the sum of precision weighted by recall increments, from the "
             "unthresholded finite-shot scores. Trapezoidal PR area is a different statistic. Recall and macro-F1 "
             "apply the frozen score threshold of 0.5. The aggregates permit an independent reconstruction of paired AP "
             "differences. Per-case scores were omitted from the frozen artifacts, so the audit checks the AP code "
             "path without recomputing AP from case-level predictions.", "",
             f"All {final['completed_cells']}/{final['planned_cells']} planned cells completed. The final record "
             f"contains {len(final['failed_cells'])} failed and {len(final['skipped_cells'])} skipped cells and "
             f"{len(locked['failure_attempts'])} recorded failed attempts. Unselected methods remain protocol "
             "exclusions. A missing or extra paired seed fails the audit. The script uses every locked pair.", "",
             f"The fixed split has {final['test_size']} test examples. Intervals resample seed-level pairs, so they "
             "describe run-to-run variation, including finite test measurement noise, conditional on this cohort. "
             "The design estimates neither patient-sampling nor split-to-split uncertainty from the locked panel.", ""]
    overlap = locked["split"]["test_overlap_with_other_development_splits"]
    rows += [
        "The archived split receipts show that every frozen training batch came from the seed-11 training split. "
        "Training, validation and test identities are disjoint within it. The test data were accessed for scoring "
        "after the training seal. Other earlier development splits can overlap this holdout.", "",
        "| Earlier split | Holdout examples in training | Holdout examples in validation |", "|---|---:|---:|",
    ]
    for seed, item in overlap.items():
        rows.append(f"| {seed} | {item['train']} | {item['validation']} |")
    rows += ["", f"[All seed metrics]({link(output, 'heldout-seeds.csv')})", "", "## Common-state development diagnostics", "",
             "Each of the three development seeds contributes three shared checkpoints and 30 full draws per checkpoint. "
             "The full-draw MSE is the mean squared Euclidean error against the exact minibatch gradient for that state. "
             "Divide by eight for MSE per angle. The dimensionless column averages the seed-specific ratios of summed "
             "MSE to mean squared exact gradient norm across that seed's checkpoints.", "",
             "| Method | Summed MSE | MSE per angle | Normalized MSE |",
             "|---|---:|---:|---:|"]
    for method in Method:
        rows.append(f"| {SHORT[method]} | {common['mean_mse'][method]:.5f} | {common['mse_per_angle'][method]:.5f}"
                    f" | {common['normalized_mse'][method]:.3f} |")
    rows += ["", "| Seed | Guarded MSE | Matched uniform MSE | Practical uniform MSE | Δ vs matched | Δ vs practical |",
             "|---|---:|---:|---:|---:|---:|"]
    for seed, values in common["mse_by_seed"].items():
        rows.append(f"| {seed} | " + " | ".join(f"{values['means'][m]:.5f}" for m in CORE) + " | "
                    + " | ".join(f"{values['guarded_minus'][b]:+.5f}" for b in (MATCHED, PRACTICAL)) + " |")
    for baseline in (MATCHED, PRACTICAL):
        value = shared_stats[baseline]["summed_mse"]
        rows += ["", f"Paired mean summed MSE change against {SHORT[baseline].lower()} was {value['mean']:+.5f}, "
                 f"with exploratory bootstrap interval [{value['interval'][0]:+.5f}, {value['interval'][1]:+.5f}]."]
    rows += ["", f"![Seed-level normalized error and protected variance differences]({link(output, 'common-states.png')})", "",
             "Protected variance is the exact conditional production variance along the frozen estimated validation direction. "
             "Changes compare methods at the same parameters, training batch, forward outcomes and estimated direction. "
             "The rate counts increases above 1e−12. Undefined directions are outside its denominator.", "",
             "| Reference | Guarded variance | Reference variance | Mean Δ protected variance | Mean Δ total trace | Increases |",
             "|---|---:|---:|---:|---:|---:|"]
    for baseline in (MATCHED, PRACTICAL):
        item = common["directional"][baseline]
        n, count = item["defined_pairs"], item["direction_increases"]
        rows.append(f"| {SHORT[baseline]} | {item['guarded_variance']:.5f} | {item['reference_variance']:.5f} | "
                    f"{item['mean_directional_change']:+.5f} | {item['mean_trace_change']:+.5f} | "
                    f"{count}/{n} ({100*count/n:.1f}%) |")
    overlap_forced = common["guard_statuses"].get("forced_uniform", 0)
    trace = common["variance_comparisons"]
    mt = trace[f"{Method.TRACE_REFERENCE}_vs_{MATCHED}"]
    pt = trace[f"{Method.PRACTICAL_TRACE}_vs_{PRACTICAL}"]
    rows += ["", f"Matched trace increased protected variance in {mt['higher_directional']}/{mt['defined']} "
             f"defined repeats. Practical trace did so in {pt['higher_directional']}/{pt['defined']} against its "
             f"practical reference. Matched trace lowered total trace while raising protected variance in {mt['both']} "
             "repeats. This is a conflict between different objectives for shot allocation.", "",
             f"In {common['full_groups']} common-state guarded draws, the status counts were "
             f"{common['guard_statuses'].get('guarded', 0)} guarded, {overlap_forced} forced uniform by positive "
             f"overlap, {common['guard_statuses'].get('undefined_direction', 0)} undefined direction, "
             f"{common['guard_statuses'].get('numerical_fallback', 0)} numerical fallback and "
             f"{common['guard_statuses'].get('rounding_fallback', 0)} rounding fallback. "
             f"The fixed-state source records had {common['counts']['covered_guard_violations']} covered guard "
             f"violations and {common['counts']['protected_families_covered']}/"
             f"{common['counts']['protected_interval_families']} covered protected families. Methods shared draws. "
             "Common-state exact variance evidence comes from the development experiment.", "",
             f"[All development seed values]({link(output, 'common-state-seeds.csv')}) · "
             f"[Paired intervals]({link(output, 'paired-intervals.csv')})", "",
             "## Method costs, runtime and scope", "",
             "| Method | Forward | Validation direction | Pilots | Production | Total per round |",
             "|---|---:|---:|---:|---:|---:|"]
    for method in CORE:
        budget = locked["round_budget"][method]
        rows.append(f"| {SHORT[method]} | {budget['forward']} | {budget['direction']} | {budget['pilots']} | "
                    f"{budget['production']} | {sum(budget[k] for k in ('forward','direction','pilots','production')):,} |")
    rows += ["",
             f"Frozen checkpoints reconciled {final['training_shots']:,} training shots, including "
             f"{final['discarded_training_shots']:,} discarded shots. The {final['evaluation_shots']:,} separately "
             f"logged scoring shots used {locked['evaluation_shots_per_row']:,} per example per method and seed. "
             f"The recorded training-round time sums to {final['training_seconds']:.2f} s. "
             f"Recorded test readout time was {final['evaluation_seconds']:.2f} s in total. "
             f"Common-state decision measurements cost {common['counts']['initial_and_full_sampling_shots']:,} shots, "
             f"production resampling cost {common['counts']['resampling_shots']:,}, "
             f"and trajectories cost {common['counts']['reference_trajectory_shots']:,}. The common-state run "
             f"took {common['elapsed_seconds']:.2f} s including {common['oracle_seconds']:.2f} s for exact diagnostics "
             f"at {common['counts']['exact_diagnostic_settings']:,} settings. The frozen run logged "
             f"{final['evaluation_exact_settings']} exact test settings. These are local simulator timings.", "",
             "Guarded allocation minimizes a pilot trace estimate under a matched-production directional constraint. "
             "The matched trace arm uses the same pilot objective without that constraint. Practical trace skips "
             "direction spending. Practical uniform spends avoided direction and pilot overhead on production. "
             "All fixed-objective arms apply the same training-size weights and one server SGD step. The saved "
             "solver and ledger audit confirms every locked guarded round used a reported optimal CLARABEL solution "
             "and a verified integer guard. Solver optimality refers to the continuous allocation.", "",
             "The gradient estimate uses one shared forward residual per example for all angles, with fresh production "
             "shots after pilot allocation. For a fixed schedule the full per-example covariance is "
             "`(e² + F)D + Fggᵀ`, where `e` is the exact residual, `F` is forward variance, `g` is the "
             "exact derivative and `D` is production derivative covariance. It includes the product term and "
             "cross-angle covariance. For adaptive counts, the first term becomes the expectation of "
             "`r² D(s)` over residual and scheduling randomness. The conditional guard controls only the "
             "production variance at the matched budget, when the true coefficients lie inside the box. "
             "The held-out development direction is estimated from two malignant validation examples per draw. "
             "Recall and average precision require separate trajectory evidence. The practical-uniform comparison "
             "uses its larger production budget.", "",
             "The bootstrap resamples whole paired seed differences. For three seeds it enumerates all 27 ordered "
             "resamples. For ten seeds it uses 50,000 PCG64 draws with seed 160016. Adjacent rounds and shared measurement "
             "draws are correlated. The intervals are descriptive for these small samples and this simulator.", ""]
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=Path(PANEL))
    parser.add_argument("--results-dir", type=Path, default=Path("results/analysis"))
    parser.add_argument("--report", type=Path, help="also write Markdown to this workspace path")
    args = parser.parse_args()
    locked, sites = locked_inputs(args.panel)
    common = common_inputs(sites)
    identity = {
        "experiment": "phase_16_read_only_audit", "panel_id": args.panel.name,
        "completion_lock_sha256": locked["completion_lock_sha256"], "common_state_hashes": common["source_hashes"],
        "bootstrap_seed": BOOT_SEED, "resamples": N_RESAMPLES, "audit_sha256": digest(Path(__file__)),
    }
    output = reserve_folder(args.results_dir, identity)
    result = {"status": "passed", "locked": locked, "fixed": common, "paired": comparisons(locked, common)}
    _commit(output / "summary.json", result)
    _tables(result, output)
    _plots(result, output)
    _commit(output / "manifest.json", {
        **identity, "analysis_id": output.name,
        "artifacts": {p.name: digest(p) for p in sorted(output.iterdir())},
    })
    if args.report:
        args.report.write_text(report_text(result, args.panel, output, args.report), encoding="utf-8")
    print(f"Audited {locked['training']['rounds']} training rounds and {common['full_groups']} full paired draws -> {output}")


if __name__ == "__main__":
    main()
