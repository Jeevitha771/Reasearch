"""Publish the verified fixed-state sweep in a separate local manuscript preview."""

import argparse
from pathlib import Path
import re

from PIL import Image

from . import phase18_final_preview as previous
from .build_manuscript import check, digest, encoded, file_bytes, read, table
from .build_phase18 import figure, replace_once
from .phase18_convergence_plots import save
from .phase18_evidence import verify_hash
from .phase18_plots import PNG_DPI
from .phase19_analysis import csv_bytes, differences, performance, risk, rows_for_csv, summarize
from .phase19_sweep import BUDGETS, GUARD, MATCHED, Method, OUTPUT as SWEEP, PRACTICAL


OUTPUT = Path("results/phase19-manuscript")
FIGURES = {
    "budget-sweep-performance": performance,
    "budget-sweep-paired": differences,
    "budget-sweep-guard-status": risk,
}


def findings(summary):
    blocks = list(summary["by_budget"].values())
    low, high = (summary["by_budget"][str(b)] for b in (BUDGETS[0], BUDGETS[-1]))
    guard = [row["methods"][GUARD] for row in blocks]
    events = [item["covered_certificate_violations"] for item in guard]
    return {
        "coverage_violations": sum(row["events"] for row in events),
        "covered": sum(row["eligible"] for row in events),
        "fallbacks": sum(row["fallback"]["events"] for row in guard),
        "forced_uniform": sum(row["forced_uniform"]["events"] for row in guard),
        "matched_mse_better": sum(row["guarded_minus_baseline"][MATCHED]["mse"]["mean"] < 0 for row in blocks),
        "practical_mse_better": sum(row["guarded_minus_baseline"][PRACTICAL]["mse"]["mean"] < 0 for row in blocks),
        "practical_mse_interval_favors_guard": sum(row["guarded_minus_baseline"][PRACTICAL]["mse"]["high"] < 0
                                                   for row in blocks),
        "practical_mse_interval_favors_uniform": sum(row["guarded_minus_baseline"][PRACTICAL]["mse"]["low"] > 0
                                                     for row in blocks),
        "practical_mse_budgets_favor_guard": [
            budget for budget, row in zip(BUDGETS, blocks, strict=True)
            if row["guarded_minus_baseline"][PRACTICAL]["mse"]["high"] < 0
        ],
        "practical_mse_budgets_favor_uniform": [
            budget for budget, row in zip(BUDGETS, blocks, strict=True)
            if row["guarded_minus_baseline"][PRACTICAL]["mse"]["low"] > 0
        ],
        "practical_mse_budgets_span_zero": [
            budget for budget, row in zip(BUDGETS, blocks, strict=True)
            if row["guarded_minus_baseline"][PRACTICAL]["mse"]["low"] <= 0
            <= row["guarded_minus_baseline"][PRACTICAL]["mse"]["high"]
        ],
        "practical_expected_mse_better": sum(row["guarded_minus_baseline"][PRACTICAL]["conditional_mse"]["mean"] < 0
                                            for row in blocks),
        "matched_directional_better": sum(row["guarded_minus_baseline"][MATCHED]["directional_variance"]["mean"] < 0
                                          for row in blocks),
        "practical_directional_better": sum(row["guarded_minus_baseline"][PRACTICAL]["directional_variance"]["mean"] < 0
                                            for row in blocks),
        "trace_comparisons": {
            method.value: {
                key: sum(row["guarded_minus_baseline"][method][key]["mean"] < 0 for row in blocks)
                for key in ("mse", "directional_variance")
            } for method in (Method.TRACE_REFERENCE, Method.PRACTICAL_TRACE)
        },
        "low_guard_vs_practical_mse": low["guarded_minus_baseline"][PRACTICAL]["mse"],
        "high_guard_vs_practical_mse": high["guarded_minus_baseline"][PRACTICAL]["mse"],
        "median_ratio_range": [
            min(row["methods"][GUARD]["metrics"]["runtime_ms"]["mean"] /
                row["methods"][PRACTICAL]["metrics"]["runtime_ms"]["mean"] for row in blocks),
            max(row["methods"][GUARD]["metrics"]["runtime_ms"]["mean"] /
                row["methods"][PRACTICAL]["metrics"]["runtime_ms"]["mean"] for row in blocks),
        ],
    }


def render_manuscript(source, manifest, summary, result):
    def budget_list(budgets):
        numbers = [f"{b:,}" for b in budgets]
        if not numbers:
            return "none of the tested budgets"
        if len(numbers) == 1:
            return numbers[0] + " shots"
        return ", ".join(numbers[:-1]) + " and " + numbers[-1] + " shots"

    anchor_count = len(manifest["anchors"])
    blocks = len(manifest["fixed_config"]["seeds"])
    abstract = (
        r"Finite measurements make federated variational gradients noisy. We study a shot allocator that "
        r"minimizes a pilot trace estimate subject to a directional variance constraint based on simultaneous "
        r"binomial intervals. In a CPU-simulated WDBC sweep, five methods used five total budgets from "
        rf"1,000 to 20,000 shots on {anchor_count} paired common states. Across the five budgets, Guarded "
        rf"had lower mean squared gradient error than matched uniform at {result['matched_mse_better']} budgets "
        rf"and lower error than practical uniform at {result['practical_mse_better']}. "
        rf"We observed {result['coverage_violations']} covered certificate violations among "
        rf"{result['covered']:,} covered guarded draws. Guarded shifted 512 shots per round from production "
        r"to proxy and pilot measurement relative to practical uniform. In the separate locked evaluation, "
        r"guarded minus practical-uniform AP was \APEffect{} percentage points, with a paired bootstrap "
        r"interval of $[\APBootLow,\APBootHigh]$ percentage points."
    )
    first = source.index(r"\begin{abstract}") + len(r"\begin{abstract}")
    last = source.index(r"\end{abstract}", first)
    text = source[:first] + "\n" + abstract + "\n" + source[last:]
    protocol = (
        rf"The shot-budget sweep fixes {anchor_count} states from already sealed matched-uniform training "
        rf"trajectories, using pre-update checkpoints 0, 10 and 29 for all {blocks} training seeds. "
        rf"We held the split, state, batch, forward, proxy and pilot streams paired within each seed, "
        rf"checkpoint and repeat. Each method was measured in {manifest['repeats']} repeats at total budgets "
        r"of 1,000, 2,000, 5,000, 10,000 and 20,000 shots. Forward, proxy and pilot counts were fixed for "
        r"each method across budgets, and the production counts spent the remaining budget. The sweep "
        r"used training and development-proxy rows from split 11."
    )
    text = replace_once(text, r"\section{Results}", protocol + "\n\n" + r"\section{Results}")

    sweep_figures = "\n\\par\\smallskip\n".join((
        figure("budget-sweep-performance", "sweep-performance",
               rf"Paired fixed-state WDBC sweep. Error is squared gradient error relative to the exact batch "
               rf"gradient. Protected variance is the exact conditional production variance along the shared "
               rf"estimated direction on defined draws. Time is the mean of per-seed median CPU simulator "
               rf"round times. Ribbons are pointwise 95\% seed-block bootstrap intervals over {blocks} seeds.", wide=True),
        figure("budget-sweep-paired", "sweep-paired",
               r"Paired guarded-minus-baseline effects for summed gradient MSE and protected variance. "
               r"Dashed lines mark zero. Ribbons are pointwise 95\% percentile intervals resampling whole "
               r"seed blocks with their checkpoints and repeats. The right panel enlarges the practical-"
               r"uniform MSE contrast from 2,000 shots onward.", wide=True),
        figure("budget-sweep-guard-status", "sweep-risk",
               r"Directional increases count differences above the same audit cutoff relative to each uniform "
               r"reference, among defined paired draws. The scheduler panel uses a smaller vertical scale "
               r"to show reference returns, including forced uniform and fallback. Fallback covers numerical, rounding and "
               r"undefined-direction outcomes.", wide=True),
    ))
    # The plates are fixed before the discussion and bibliography, preserving figure numbering.
    sweep_figures = re.sub(r"\\begin\{figure\*\}\[t\]\s*\\centering|\\end\{figure\*\}", "", sweep_figures)
    # The 7.12-inch standalone export shrinks only enough to fit the three plates on one page.
    sweep_figures = sweep_figures.replace(r"width=\textwidth", r"width=.92\textwidth")
    plate = "\\FinalResultsPlate{\n" + sweep_figures + "\n}\n\n"
    low, high = (result[k] for k in ("low_guard_vs_practical_mse", "high_guard_vs_practical_mse"))
    matched_trace, practical_trace = (result["trace_comparisons"][method]
                                      for method in (Method.TRACE_REFERENCE, Method.PRACTICAL_TRACE))
    sweep = (
        r"\subsection{Paired development shot-budget sweep}" + "\n"
        + rf"The sweep recorded {summary['accounting']['round_records']:,} complete policy rounds and "
        rf"{summary['accounting']['total_shots']:,} measured shots. Exact diagnostics used "
        rf"{summary['accounting']['offline_exact_settings']:,} settings outside the allocation loop. "
        r"Figure~\ref{fig:sweep-performance} shows the mean errors, protected variance, and simulator time. "
        r"Figure~\ref{fig:sweep-paired} resolves paired differences. "
        rf"At 1,000 and 20,000 shots the guarded-minus-practical-uniform MSE gaps were {low['mean']:+.5f} and "
        rf"{high['mean']:+.5f}, with pointwise intervals $[{low['low']:+.5f},{low['high']:+.5f}]$ "
        rf"and $[{high['low']:+.5f},{high['high']:+.5f}]$. "
        r"The frequency of directional increases and uniform returns appears in Figure~\ref{fig:sweep-risk}. "
        rf"Among the {sum(row['methods'][GUARD]['measured_rounds'] for row in summary['by_budget'].values()):,} "
        rf"guarded rounds there were {result['fallbacks']} fallbacks and {result['forced_uniform']} "
        rf"forced-uniform decisions. The audit counted {result['coverage_violations']} certificate "
        rf"violations among {result['covered']:,} covered, defined guarded draws."
    )
    discussion = (
        r"\section{Discussion}" + "\n"
        r"Guarded, matched uniform and matched trace each spend 608 nonproduction shots. Practical trace "
        r"spends 480 and practical uniform 96. Guarded forgoes 512 production shots relative to practical uniform, "
        r"or 51.2\% of the total budget at 1,000 shots and "
        r"2.56\% at 20,000. "
        rf"Guarded reduced mean protected variance at {result['matched_directional_better']} budgets "
        rf"against matched uniform and at {result['practical_directional_better']} against practical uniform. "
        rf"Compared with matched trace, Guarded had lower mean MSE at {matched_trace['mse']} budgets and "
        rf"lower mean protected variance at {matched_trace['directional_variance']}. Compared with practical "
        rf"trace, these counts were {practical_trace['mse']} and {practical_trace['directional_variance']}, respectively. "
        rf"Against practical uniform, the pointwise MSE intervals favored Guarded at "
        rf"{budget_list(result['practical_mse_budgets_favor_guard'])} and practical uniform at "
        rf"{budget_list(result['practical_mse_budgets_favor_uniform'])}. They included zero at "
        rf"{budget_list(result['practical_mse_budgets_span_zero'])}. "
        r"An offline decomposition adds the exact conditional production trace to the squared forward "
        rf"error for the recorded batches and residuals. On this expected squared error, Guarded was lower "
        rf"than practical uniform at {result['practical_expected_mse_better']} budgets. "
        rf"The ratio of guarded to practical-uniform simulator time ranged from "
        rf"{result['median_ratio_range'][0]:.2f} to {result['median_ratio_range'][1]:.2f} across budget levels."
    )
    methods = (GUARD, MATCHED, PRACTICAL, Method.TRACE_REFERENCE, Method.PRACTICAL_TRACE)
    table_rows = [
        [f"{budget:,}", *(f"{summary['by_budget'][str(budget)]['methods'][method]['metrics']['mse']['mean']:.5f}"
                          for method in methods)] for budget in BUDGETS
    ]
    mses = table("Mean gradient MSE in the paired budget sweep by method. G is Guarded, MU and PU "
                 "are matched and practical uniform, and MT and PT are matched and practical trace.",
                 "tab:sweep", ("Shots", "G", "MU", "PU", "MT", "PT"), table_rows).replace("[t]", "[!t]", 1)
    table_anchor = r"\input{generated/tables.tex}"
    text = replace_once(text, table_anchor, table_anchor + "\n\n" + mses)
    discussion += "\n\n" + r"Table~\ref{tab:sweep} reports the mean MSE at each budget."
    target = r"\section{Limitations, Ethics, and Availability}"
    text = replace_once(text, target, plate + sweep + "\n\n" + discussion + "\n\n" + target)
    text = replace_once(text, "External clinical or hardware generalization requires separate studies.",
                        "The pointwise sweep intervals describe matched-uniform states from one split. "
                        "Changing the fixed pilot or proxy counts could change the comparison. Retraining "
                        "at each budget and any effect on accuracy require separate evaluation. Reported times "
                        "use a CPU simulator. External clinical or hardware generalization requires separate studies.")
    old = ("A full-box guard provides a checked conditional variance comparison at equal production cost in this "
           "simulation. Practical uniform achieves lower common-state gradient MSE after reclaiming overhead, "
           "and the held-out paired AP interval spans zero. The difference between the two uniform references "
           "is essential for assessing whether an allocation is worth its measurement cost.")
    text = replace_once(text, old,
                        r"A full-box guard supports a checked conditional variance comparison at equal "
                        r"production cost. Across the five total budgets, the practical comparison also "
                        r"depends on how many production shots the proxy and pilots consume. The sweep "
                        r"estimates fixed-state trade-offs, and the separate locked AP interval spans zero.")
    return replace_once(text, "\\IEEEtriggeratref{4}\n", "")


def build(output):
    check(not output.exists(), f"use a fresh manuscript directory: {output}")
    previous.verify(previous.OUTPUT)
    manifest, verified = (read(SWEEP / name) for name in ("manifest.json", "verified.json"))
    for name, checksum in verified["accounting"]["state_file_sha256"].items():
        verify_hash(SWEEP / name, checksum)
    summary = summarize(manifest, verified)
    conclusion = findings(summary)
    old = read(previous.OUTPUT / "provenance.json")
    output.mkdir(parents=True)
    for name in old["output_sha256"]:
        if name != "preview.tex":
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(file_bytes(previous.OUTPUT / name))
    for name, plot in FIGURES.items():
        save(plot(summary), output / "figures", name)
    (output / "sweep-summary.json").write_bytes(encoded(summary))
    (output / "sweep-findings.json").write_bytes(encoded(conclusion))
    (output / "sweep-methods.csv").write_bytes(csv_bytes(rows_for_csv(summary)))
    effects = [{"budget": b, "baseline": name,
                **{f"{k}_{part}": value for k, stats in vals.items() for part, value in stats.items()}}
               for b in BUDGETS for name, vals in summary["by_budget"][str(b)]["guarded_minus_baseline"].items()]
    (output / "sweep-paired.csv").write_bytes(csv_bytes(effects))
    source = file_bytes(previous.OUTPUT / "preview.tex").decode()
    (output / "preview.tex").write_bytes(render_manuscript(source, manifest, summary, conclusion).encode())
    files = [SWEEP / "manifest.json", SWEEP / "verified.json", previous.OUTPUT / "preview.pdf",
             previous.OUTPUT / "provenance.json", Path("scripts/phase19_analysis.py"), Path("scripts/build_phase19.py")]
    provenance = {
        "phase": 19, "png_dpi": PNG_DPI,
        "inputs": {p.as_posix(): digest(file_bytes(p)) for p in files},
        "output_sha256": {p.relative_to(output).as_posix(): digest(file_bytes(p))
                          for p in output.rglob("*") if p.is_file()},
    }
    (output / "provenance.json").write_bytes(encoded(provenance))
    print(f"Built the Phase 19 manuscript and {len(FIGURES)} sweep figures in {output}")


def verify(output):
    provenance = read(output / "provenance.json")
    for name, checksum in provenance["inputs"].items():
        verify_hash(Path(name), checksum)
    for name, checksum in provenance["output_sha256"].items():
        verify_hash(output / name, checksum)
    check(file_bytes(output / "preview.pdf").startswith(b"%PDF-"), "missing compiled manuscript")
    log = (output / "preview.log").read_text(encoding="utf-8", errors="replace")
    check(not re.search(r"Overfull|too (?:large|tall)|(?:Citation|Reference).*undefined|"
                        r"undefined (?:citations|references)", log, re.I), "layout or citation error")
    for key in FIGURES:
        name = f"figures/{key}.pdf"
        pdf = file_bytes(output / name)
        check(f"<use {name}>" in log and pdf.startswith(b"%PDF-")
              and not re.search(rb"/Subtype\s*/Image\b", pdf), f"missing vector figure {key}")
        with Image.open(output / "figures" / f"{key}.png") as png:
            png.verify()
            check(png.width >= 2000 and all(abs(dpi-PNG_DPI) < .1 for dpi in png.info["dpi"]),
                  f"invalid PNG resolution for {key}")
    keys = re.findall(r"\\bibitem\s*(?:\[[^}]+\])?\{([^}]+)\}",
                      (output / "preview.bbl").read_text(encoding="utf-8"))
    check(sorted(keys) == read(output / "evidence.json")["source_review"]["cited_keys"], "bibliography changed")
    aux = (output / "preview.aux").read_text(encoding="utf-8")
    pages = dict((label, int(page)) for label, page in re.findall(
        r"\\newlabel\{([^}]+)\}\{\{[^}]+\}\{(\d+)\}\}", aux))
    check(all(pages[label] < pages["page:refs"]
              for label in ("fig:confusion", "fig:sweep-performance", "fig:sweep-paired", "fig:sweep-risk")),
          "a final plate is missing or follows the bibliography")
    print(f"Verified the prior preview hash, the three sweep figures, and all {len(keys)} compiled references.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    (build if args.command == "build" else verify)(args.output)


if __name__ == "__main__":
    main()
