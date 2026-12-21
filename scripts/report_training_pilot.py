"""Audit completed pilot checkpoints and plot the exploratory validation curves."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from foqfl.config import Method, RunConfig


def audit_checkpoints(folder, manifest, report):
    config = RunConfig(**{**manifest["config"], "seeds": tuple(manifest["config"]["seeds"])})
    total = 0
    for seed in config.seeds:
        digests, initial = {}, None
        for method in Method:
            paths = sorted((folder / f"seed-{seed}" / method.value).glob("round-*.json"))
            if len(paths) != config.rounds:
                raise ValueError(f"{seed}/{method.value} has missing or excess checkpoints")
            previous = None
            training_budget = config.budget(method)
            for index, path in enumerate(paths):
                record = json.loads(path.read_text(encoding="utf-8"))
                row = record["round"]
                if (row["seed"], row["method"], row["round_index"]) != (seed, method.value, index):
                    raise ValueError(f"misidentified checkpoint in {path}")
                if index == 0 and initial is None:
                    initial = row["theta_old"]
                if row["theta_old"] != (initial if previous is None else previous):
                    raise ValueError(f"theta discontinuity in {path}")
                expected = np.asarray(row["theta_old"]) - config.learning_rate * np.asarray(row["gradient"])
                np.testing.assert_array_equal(expected, row["theta_new"], err_msg=str(path))
                previous = row["theta_new"]
                if digests.setdefault(index, row["batch_digest"]) != row["batch_digest"]:
                    raise ValueError(f"batch pairing mismatch in {path}")
                discarded = {event["request"] for event in record["ledger"] if event["kind"] == "DiscardRecord"}
                totals, seen, production = Counter(), set(), {}
                discarded_shots = 0
                for event in record["ledger"]:
                    if event["kind"] != "ShotRecord":
                        continue
                    ctx, n = event["context"], event["actual_shots"]
                    cell = (ctx["stage"], ctx["client"], ctx["example"], ctx["angle"], ctx["sign"])
                    if (ctx["method"] != method or ctx["round"] != index or cell in seen
                            or not 0 <= event["plus_counts"] <= n or event["repetitions"] != 1
                            or n != event["shots_per_repeat"]):
                        raise ValueError(f"invalid shot ledger entry in {path}")
                    seen.add(cell)
                    totals[ctx["stage"]] += n
                    discarded_shots += n if event["request"] in discarded else 0
                    if ctx["stage"] == "production":
                        production[cell[1:]] = n
                cells = [(client, example, angle, sign) for client in range(config.clients)
                         for example in range(config.batch_size) for angle in range(config.angles)
                         for sign in (1, -1)]
                counts = [production[cell] for cell in cells]
                actual = (totals["train_forward"], totals["validation_forward"] + totals["validation_shift"],
                          totals["pilot"], totals["production"])
                expected_budget = (training_budget.forward, training_budget.direction,
                                   training_budget.pilots, training_budget.production)
                if (counts != row["allocation"]["shots"] or len(production) != len(cells)
                        or min(counts) < config.min_production_per_sign or actual != expected_budget
                        or totals != Counter(row["actual_stage_shots"]) or discarded_shots != row["discarded_shots"]
                        or sum(actual) != row["total_shots"] or sum(actual) != config.shots_per_round):
                    raise ValueError(f"shot totals or per-sign allocation mismatch in {path}")
                if record["validation"]["exact_settings"] != manifest["evaluation_size"]:
                    raise ValueError(f"validation exact-call accounting mismatch in {path}")
                if report["seeds"][str(seed)]["arms"][method]["validation_curve"][index + 1] != {
                    "updates": index + 1, **record["validation"]["metrics"],
                }:
                    raise ValueError(f"curve does not match checkpoint in {path}")
                total += sum(actual)
    if total != report["total_training_shots"]:
        raise ValueError("summary shot total differs from the checkpoint audit")
    print(f"Audited {len(config.seeds) * len(Method) * config.rounds} checkpoints, {total} measured shots")


def plot_curves(report, output):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), layout="constrained", sharey=True)
    titles = (("average_precision", "Average precision"), ("malignant_recall", "Malignant recall"),
              ("macro_f1", "Macro-F1"))
    names = ("Guarded", "Matched uniform", "Matched trace", "Practical trace", "Practical uniform")
    colors = ("#145DA0", "#5B626D", "#AE510A", "#8F53A1", "#00735D")
    for ax, (metric, title) in zip(axes, titles, strict=True):
        for method, name, color, style in zip(Method, names, colors, ("-", "--", "-.", ":", "-"), strict=True):
            series = [[point[metric] for point in seed["arms"][method]["validation_curve"]]
                      for seed in report["seeds"].values()]
            ax.plot(np.mean(series, axis=0), color=color, linestyle=style, label=name, linewidth=1.7)
        ax.set(title=title, xlabel="Completed updates", ylim=(0, 1.02))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Exploratory WDBC validation\nMean across three paired seeds", fontsize=13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    with output.open("xb") as file:
        fig.savefig(file, format="png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    audit_checkpoints(args.run, manifest, summary)
    chart = args.run / "validation-curves.png"
    if not chart.exists():
        plot_curves(summary, chart)
    print(f"Validation curves in {chart}")


if __name__ == "__main__":
    main()
