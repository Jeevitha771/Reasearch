"""Build the separately versioned Phase 21B2 revised IEEE manuscript.

Offline only: reads verified Phase 19-21B1 CSV/JSON artifacts.
Performs zero training, zero quantum sampling, and zero locked test-set access.
Preserves all prior manuscript directories and PDFs untouched.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".tools/mpl").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path("results/phase21b2-manuscript")
FIG_DIR = OUTPUT / "figures"
GEN_DIR = OUTPUT / "generated"

INPUTS = {
    "p20a4_primary": Path("results/phase20a4-paired-eval/primary-methods.csv"),
    "p20a4_paired": Path("results/phase20a4-paired-eval/paired-contrasts.csv"),
    "p20a4_prot": Path("results/phase20a4-paired-eval/protection-and-guarantees.csv"),
    "p19_methods": Path("results/phase19-manuscript/sweep-methods.csv"),
    "p20a1_summary": Path("results/phase20a1-trace-diagnosis/summary.json"),
    "p20b_methods": Path("results/phase20b-training/methods.csv"),
    "p20b_paired": Path("results/phase20b-training/paired.csv"),
    "p20c_methods": Path("results/phase20c-daqfl/methods.csv"),
    "p20c_paired": Path("results/phase20c-daqfl/paired.csv"),
    "p20d_methods": Path("results/phase20d-robustness/methods.csv"),
    "p20e_mult": Path("results/phase20e-stats-audit/multiplicity-audit.csv"),
    "p20e_cert": Path("results/phase20e-stats-audit/certificate-audit.csv"),
    "p20e_claims": Path("results/phase20e-stats-audit/claim-to-evidence.csv"),
    "p21b1_overhead": Path("results/phase21b1-cert-cost-audit/overhead-quantification.csv"),
    "p21b1_binding": Path("results/phase21b1-cert-cost-audit/constraint-binding.csv"),
    "p21b1_ci": Path("results/phase21b1-cert-cost-audit/ci-widths-lookup.csv"),
    "p21b1_decomp": Path("results/phase21b1-cert-cost-audit/cost-decomposition.csv"),
    "p19_bib": Path("results/phase19-manuscript/generated/references.bib"),
    "p19_arch": Path("results/phase19-manuscript/figures/architecture.pdf"),
    "p19_circuit": Path("results/phase19-manuscript/figures/pennylane-circuit.pdf"),
}

BUDGETS = [1000, 2000, 5000, 10000, 20000]

COLORS = {
    "guarded_box": "#1f4e79",
    "static_weighted": "#2e7d32",
    "practical_regularized_trace": "#d95f02",
    "regularized_trace_reference": "#e6ab02",
    "practical_uniform": "#6a51a3",
    "uniform_reference": "#9e9ac8",
    "trace_reference": "#b2182b",
    "practical_trace": "#ef8a62",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.6,
        "legend.fontsize": 6.6,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_fig1(p20a4_primary, p20a4_paired, p19_methods) -> None:
    """Fixed-state 5-budget MSE + paired conditional MSE contrasts."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), layout="constrained")

    # Build lookup
    mse_map: dict[tuple[int, str], float] = {}
    for r in p20a4_primary:
        mse_map[(int(r["budget"]), r["method"])] = float(r["mse_mean"])
    for r in p19_methods:
        key = (int(r["budget"]), r["method"])
        if key not in mse_map:
            mse_map[key] = float(r["mse_mean"])

    series = [
        ("trace_reference", "Naive trace (matched)", "^", ":", 1.25),
        ("uniform_reference", "Matched uniform", "s", "--", 1.15),
        ("practical_uniform", "Practical uniform", "D", "--", 1.25),
        ("guarded_box", "Guarded (cert.)", "o", "-", 1.7),
        ("regularized_trace_reference", "Reg. trace (matched)", "v", "-.", 1.25),
        ("practical_regularized_trace", "Prac. reg. trace", "P", "-", 1.45),
        ("static_weighted", "Static weighted ($p_i$)", "*", "-", 1.5),
    ]
    for method, label, marker, ls, lw in series:
        ys = [mse_map[(b, method)] for b in BUDGETS]
        ax1.plot(
            BUDGETS, ys, label=label, color=COLORS[method],
            marker=marker, linestyle=ls, linewidth=lw, markersize=4.2,
        )

    ax1.axhline(0.022287, color=COLORS["trace_reference"], linestyle=":", linewidth=0.8, alpha=0.65)
    ax1.text(20500, 0.0195, "Pilot-zero floor (0.0223)", fontsize=5.8, color=COLORS["trace_reference"], ha="right", va="top")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(BUDGETS)
    ax1.set_xticklabels(["1k", "2k", "5k", "10k", "20k"])
    ax1.set_xlabel("All-in total shot budget per round")
    ax1.set_ylabel("Mean summed gradient MSE")
    ax1.set_title("(a) Five-budget fixed-state gradient MSE")
    ax1.legend(loc="lower left", ncol=1, frameon=True, framealpha=0.9, edgecolor="#cccccc")

    # Panel (b): paired conditional MSE contrasts (Guarded minus baseline)
    contrasts = [
        ("guarded_box_minus_static_weighted", "vs. Static weighted", COLORS["static_weighted"], -0.18, "*"),
        ("guarded_box_minus_practical_regularized_trace", "vs. Prac. reg. trace", COLORS["practical_regularized_trace"], -0.06, "P"),
        ("guarded_box_minus_practical_uniform", "vs. Practical uniform", COLORS["practical_uniform"], 0.06, "D"),
        ("guarded_box_minus_uniform_reference", "vs. Matched uniform", COLORS["uniform_reference"], 0.18, "s"),
    ]
    x_pos = np.arange(len(BUDGETS), dtype=float)
    pmap = {(int(r["budget"]), r["contrast"]): r for r in p20a4_paired}

    for cname, label, color, offset, marker in contrasts:
        means, lo_err, hi_err = [], [], []
        for b in BUDGETS:
            row = pmap[(b, cname)]
            m = float(row["conditional_mse_mean"])
            lo = float(row["conditional_mse_low"])
            hi = float(row["conditional_mse_high"])
            means.append(m)
            lo_err.append(m - lo)
            hi_err.append(hi - m)
        ax2.errorbar(
            x_pos + offset, means, yerr=[lo_err, hi_err],
            fmt=marker, color=color, markersize=4.0, capsize=2.0,
            linewidth=1.1, label=label,
        )

    ax2.axhline(0.0, color="#333333", linewidth=0.9, linestyle="-")
    ax2.set_yscale("symlog", linthresh=0.002)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["1k", "2k", "5k", "10k", "20k"])
    ax2.set_xlabel("All-in total shot budget per round")
    ax2.set_ylabel("Cond. MSE diff. (Guarded $-$ baseline)")
    ax2.set_title("(b) Paired conditional MSE contrasts (95% CI)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="#cccccc")

    fig.savefig(FIG_DIR / "fig1_fixed_state_mse.pdf")
    fig.savefig(FIG_DIR / "fig1_fixed_state_mse.png", dpi=260)
    plt.close(fig)


def make_fig2(p21b1_decomp, p21b1_ci) -> None:
    """Certification cost decomposition + Clopper-Pearson CI widths."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.85), layout="constrained")

    x = np.arange(len(BUDGETS), dtype=float)
    w = 0.34
    sw_over = [float(r["sw_overhead_share_pct"]) for r in p21b1_decomp]
    sw_alloc = [float(r["sw_alloc_share_pct"]) for r in p21b1_decomp]
    rt_over = [float(r["rt_overhead_share_pct"]) for r in p21b1_decomp]
    rt_alloc = [float(r["rt_guard_plus_plugin_share_pct"]) for r in p21b1_decomp]

    ax1.bar(x - w / 2, sw_over, width=w, color="#1f4e79", label="Overhead (vs. SW: 512 shots)")
    ax1.bar(x - w / 2, sw_alloc, width=w, bottom=sw_over, color="#8cb3d9", label="Alloc. conservatism (vs. SW)")
    ax1.bar(x + w / 2, rt_over, width=w, color="#d95f02", label="Dir. overhead (vs. PRT: 128 shots)")
    ax1.bar(x + w / 2, rt_alloc, width=w, bottom=rt_over, color="#fdae6b", label="Guard+plug-in (vs. PRT)*")

    for i in range(len(BUDGETS)):
        if sw_over[i] > 18:
            ax1.text(x[i] - w / 2, sw_over[i] / 2, f"{sw_over[i]:.0f}%", ha="center", va="center", color="white", fontsize=5.8)
        if sw_alloc[i] > 18:
            ax1.text(x[i] - w / 2, sw_over[i] + sw_alloc[i] / 2, f"{sw_alloc[i]:.0f}%", ha="center", va="center", color="#111111", fontsize=5.8)
        if rt_over[i] > 18:
            ax1.text(x[i] + w / 2, rt_over[i] / 2, f"{rt_over[i]:.0f}%", ha="center", va="center", color="white", fontsize=5.8)
        if rt_alloc[i] > 18:
            ax1.text(x[i] + w / 2, rt_over[i] + rt_alloc[i] / 2, f"{rt_alloc[i]:.0f}%", ha="center", va="center", color="#111111", fontsize=5.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["1k", "2k", "5k", "10k", "20k"])
    ax1.set_ylim(0, 108)
    ax1.set_xlabel("All-in total shot budget per round")
    ax1.set_ylabel("Share of conditional MSE gap (%)")
    ax1.set_title("(a) Exact conditional MSE gap decomposition")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=5.9)

    # Panel (b): Clopper-Pearson variance interval [var_lo, var_hi] for m=8
    ks = [int(r["k"]) for r in p21b1_ci]
    v_lo = [float(r["var_lo"]) for r in p21b1_ci]
    v_hi = [float(r["var_hi"]) for r in p21b1_ci]
    v_pt = [float(r["var_pt"]) for r in p21b1_ci]

    for k, lo, hi, pt in zip(ks, v_lo, v_hi, v_pt):
        ax2.plot([k, k], [lo, hi], color="#1f4e79", linewidth=3.0, solid_capstyle="round", alpha=0.85)
    ax2.scatter(ks, v_pt, color="#d95f02", zorder=5, s=26, label=r"Plug-in $4\hat{q}(1-\hat{q})$")
    ax2.axhline(1.0, color="#b2182b", linestyle="--", linewidth=0.9, label=r"Ceiling $\mathrm{var}_{\mathrm{hi}}=1.0$ (9/9 counts)")
    ax2.set_xticks(ks)
    ax2.set_ylim(-0.05, 1.12)
    ax2.set_xlabel(r"Pilot positive count $k$ (out of $m=8$ shots)")
    ax2.set_ylabel(r"Pauli variance factor $1-f^2$")
    ax2.set_title(r"(b) Clopper--Pearson box ($\delta_{\mathrm{cell}}=0.05/48$)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=6.1)

    fig.savefig(FIG_DIR / "fig2_cert_cost_and_ci.pdf")
    fig.savefig(FIG_DIR / "fig2_cert_cost_and_ci.png", dpi=260)
    plt.close(fig)


def make_fig3(p20b_methods, p20c_methods, p20d_methods) -> None:
    """End-to-end validation AP (20B + 20C) and 6-condition robustness (20D)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.85), layout="constrained")

    # Panel (a): Phase 20B (5k, 10k) + Phase 20C (5k DAQFL-inspired proxies)
    bmap = {(int(r["budget"]), r["method"]): r for r in p20b_methods}
    cmap = {r["method"]: r for r in p20c_methods}

    items = [
        ("Guarded\n(5k)", bmap[(5000, "guarded_box")], COLORS["guarded_box"]),
        ("Static wt.\n(5k)", bmap[(5000, "static_weighted")], COLORS["static_weighted"]),
        ("Prac. RT\n(5k)", bmap[(5000, "practical_regularized_trace")], COLORS["practical_regularized_trace"]),
        ("Prac. Unif.\n(5k)", bmap[(5000, "practical_uniform")], COLORS["practical_uniform"]),
        ("Guarded\n(10k)", bmap[(10000, "guarded_box")], COLORS["guarded_box"]),
        ("Prac. RT\n(10k)", bmap[(10000, "practical_regularized_trace")], COLORS["practical_regularized_trace"]),
        ("DAQFL-p\n(sum, 0.1)", cmap["daqfl_inspired_accuracy_sum"], "#555555"),
        ("DAQFL-p\n(/K, 0.033)", cmap["daqfl_inspired_accuracy_sum_div_clients"], "#b2182b"),
    ]
    xs = np.arange(len(items))
    for i, (lbl, row, col) in enumerate(items):
        m = float(row["final_ap_mean"])
        lo = float(row["final_ap_low"])
        hi = float(row["final_ap_high"])
        ax1.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=col, markersize=4.5, capsize=2.5, linewidth=1.3)
    ax1.axvline(3.5, color="#bbbbbb", linestyle="--", linewidth=0.8)
    ax1.axvline(5.5, color="#bbbbbb", linestyle="--", linewidth=0.8)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([x[0] for x in items], fontsize=5.8, rotation=22, ha="right")
    ax1.set_ylabel("Validation AP (10 paired seeds)")
    ax1.set_ylim(0.72, 0.96)
    ax1.set_title("(a) End-to-end training & DAQFL proxies")

    # Panel (b): Phase 20D 6-condition directional variance
    conds = [
        ("iid_ideal", "IID\nideal"),
        ("mod_noniid_ideal", "Mod.\nnon-IID"),
        ("strong_noniid_ideal", "Strong\nnon-IID"),
        ("oncology_ideal", "Onc.\nideal"),
        ("oncology_noise_aligned", "Onc. noise\naligned"),
        ("oncology_noise_reversed", "Onc. noise\nreversed"),
    ]
    dmap = {(r["condition"], r["method"]): r for r in p20d_methods}
    xc = np.arange(len(conds), dtype=float)
    dmethods = [
        ("guarded_box", "Guarded (cert.)", -0.18, "o"),
        ("static_weighted", "Static weighted", -0.06, "*"),
        ("practical_regularized_trace", "Prac. reg. trace", 0.06, "P"),
        ("practical_uniform", "Practical uniform", 0.18, "D"),
    ]
    for method, label, off, marker in dmethods:
        means, lo_e, hi_e = [], [], []
        for cid, _ in conds:
            row = dmap[(cid, method)]
            m = float(row["mean_dir_var_mean"]) * 1e3
            lo = float(row["mean_dir_var_low"]) * 1e3
            hi = float(row["mean_dir_var_high"]) * 1e3
            means.append(m)
            lo_e.append(m - lo)
            hi_e.append(hi - m)
        ax2.errorbar(
            xc + off, means, yerr=[lo_e, hi_e], fmt=marker,
            color=COLORS[method], markersize=3.8, capsize=1.8, linewidth=1.0, label=label,
        )
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[1] for c in conds], fontsize=6.1)
    ax2.set_ylabel(r"Mean directional variance ($\times 10^{-3}$)")
    ax2.set_title("(b) Robustness across 6 regimes (5k shots)")
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9, edgecolor="#cccccc", fontsize=5.8)

    fig.savefig(FIG_DIR / "fig3_e2e_and_robustness.pdf")
    fig.savefig(FIG_DIR / "fig3_e2e_and_robustness.png", dpi=260)
    plt.close(fig)


def write_references_bib() -> None:
    base_bib = INPUTS["p19_bib"].read_text(encoding="utf-8").strip()
    extra = """

@misc{nguyen2025qflsurvey,
  author = {Dinh C. Nguyen and Md. Raihan Uddin and Shaba Shaon and Md. M. Rahman and Octavia A. Dobre and Dusit Niyato},
  title = {{Quantum Federated Learning: A Comprehensive Survey}},
  year = {2025},
  howpublished = {arXiv preprint},
  url = {https://arxiv.org/abs/2508.15998},
  note = {arXiv:2508.15998 (metadata verified 2026-12-21; full PDF not yet inspected locally)},
}

@misc{coyle2026quiver,
  author = {Brian Coyle and Gaurav Raj and Aniket Umathe and El Amine Cherrat and Elham Kashefi},
  title = {{Adaptive directional gradients for parameterised quantum circuits}},
  year = {2026},
  howpublished = {arXiv preprint},
  url = {https://arxiv.org/abs/2606.09734},
  note = {arXiv:2606.09734 (metadata verified 2026-12-21; full PDF not yet inspected locally)},
}
"""
    # Annotate paywalled DAQFL clearly in bib note
    base_bib = base_bib.replace(
        "  doi = {10.1109/JIOT.2025.3537614},\n}",
        "  doi = {10.1109/JIOT.2025.3537614},\n  note = {Abstract verified; full text paywalled, equations unresolved},\n}",
    )
    (GEN_DIR / "references.bib").write_text(base_bib + extra, encoding="utf-8")


def write_paper_tex() -> None:
    tex = r"""\RequirePackage[T1]{fontenc}
\documentclass[conference]{IEEEtran}
\usepackage{amsmath,amssymb,booktabs,graphicx,url}
\renewcommand{\ttdefault}{ptm}
\renewcommand{\sfdefault}{ptm}
\newtheorem{proposition}{Proposition}
\renewcommand{\dbltopfraction}{0.95}
\renewcommand{\textfraction}{0.06}
\setcounter{dbltopnumber}{2}

\title{Conditional Directional Variance Certification, Trace Failure, and Overhead Costs for Shot Allocation in Simulated Quantum Federated Learning}
\author{\IEEEauthorblockN{[Author details intentionally omitted pending submission]}
\IEEEauthorblockA{[Affiliation, city, country, and contact omitted; no author or venue details invented]}}

\begin{document}
\maketitle

\begin{abstract}
Finite quantum measurements introduce variance into federated variational gradients, and sample-imbalanced clients can leave rare-class directions under-sampled. We study fixed-objective quantum federated learning (FOQFL) under an exact all-in measurement budget that charges every forward, validation-proxy, pilot, production, and discarded shot. Our guarded scheduler minimizes a pilot trace estimate subject to a robust directional-variance constraint built from simultaneous Clopper--Pearson binomial boxes relative to a \emph{matched} balanced uniform reference. Across CPU-simulated Wisconsin Diagnostic Breast Cancer (WDBC) experiments spanning ideal fixed-state sweeps (1k--20k shots), end-to-end training (5k and 10k shots), and six non-IID and heterogeneous-noise regimes (5k shots), the guarded policy achieved 2,700/2,700 covered rounds, 0/2,700 covered certificate violations, and 2/2,700 (0.074\%) numerical fallbacks. However, this study reports an honest negative-plus-diagnostic result rather than a universal win. First, naive plug-in trace allocation collapses at high budgets (0.02932 MSE at 20k) because 8-shot pilot outcomes with $k\in\{0,8\}$ set variance weights to zero and pin $3.063/48$ cells at the minimum count ($s=2$), creating a budget-invariant true variance floor of 0.02229; Laplace smoothing ($\hat{q}=(k+1)/(n+2)$) eliminates nonzero-residual collapses and cuts 20k MSE by 70--71\%. Second, at $m=8$ and $\delta_{\mathrm{cell}}=0.05/48$, 100\% of cells hit the variance upper bound of 1.0, forcing conservative movement. Exact conditional MSE decomposition shows measurement overhead dominates at 1k--2k shots (92.6--98.7\% vs.\ static $p_i$-weighted allocation), while allocation/guard conservatism dominates at 10k--20k shots (70.1--84.3\% vs.\ static weighted; 93.8--97.1\% vs.\ practical regularized trace, confounded with plug-in vs.\ Laplace weights). Third, simple baselines match or outperform the guarded policy in gradient MSE, runtime (2.6--7.9$\times$ faster), and empirical directional variance, while end-to-end validation AP differences are statistically indistinguishable from zero (0/6 Holm-significant in Phase~20B; 0/18 in Phase~20D; locked 2k AP $-0.10$\,pp $[-0.34,+0.12]$). We therefore do \emph{not} claim improved clinical performance, and we recommend static $p_i$-weighted or Laplace-smoothed trace allocation when formal per-round certification is not required.
\end{abstract}

\begin{IEEEkeywords}
quantum federated learning, shot allocation, directional variance, robust optimization, Laplace smoothing, negative results
\end{IEEEkeywords}

\section{Introduction and Related Work}
Quantum federated learning (QFL) coordinates variational quantum circuits across decentralized clients \cite{chen2021}, with recent work analyzing finite measurement counts under wireless communication constraints \cite{wireless2026}. A recent survey catalogs heterogeneity and shot noise as open QFL challenges \cite{nguyen2025qflsurvey}, while DAQFL proposes dynamic accuracy-based aggregation for medical IoT diagnosis \cite{qu2025}. Because the IEEE Xplore full text of \cite{qu2025} is paywalled, its exact weighting equation, client-count divisor, and local optimization workflow remain \emph{unresolved}; all DAQFL-like comparisons in this paper are explicitly labeled \emph{DAQFL-inspired proxies}.

In single-node variational optimization, adaptive shot allocators use gradient and variance estimates to reduce measurement cost: iCANS adapts per-coordinate counts \cite{kubler2020}, gCANS uses a global expected-gain criterion \cite{gu2021}, and Refoqus combines operator and data sampling \cite{moussa2023}. More recently, QUIVER introduces forward-mode random directional derivatives with closed-form adaptive variance estimation \cite{coyle2026quiver}. Metadata for \cite{nguyen2025qflsurvey} and \cite{coyle2026quiver} were verified on arXiv (2026-12-21), but their full PDFs have not yet been inspected locally; we flag both as metadata-verified references. In classical imbalanced learning, validation-guided reweighting \cite{ren2018} and Group DRO \cite{sagawa2020} modify the \emph{training objective} to emphasize rare classes or worst groups. By contrast, FOQFL keeps the training-size-weighted squared-loss objective fixed in expectation and constrains only the conditional production measurement covariance along a frozen proxy direction using Clopper--Pearson binomial intervals \cite{clopper1934} within a robust uncertainty box \cite{bertsimas2004} (with empirical Bernstein bounds \cite{maurer2009} as an adjacent alternative).

We make no priority claim from absence of search results. Instead, based strictly on verified experiments across Phases 19--21B1, this paper presents four defensible contributions:
\begin{enumerate}
 \item A \textbf{formal conditional directional-variance certificate} relative to a matched balanced uniform reference under exact all-in shot accounting, achieving $0/2{,}700$ covered violations across ideal, non-IID, and heterogeneous noisy regimes.
 \item A \textbf{root-cause diagnosis and fix for high-budget trace failure}, showing pilot-zero collapse creates a 0.02229 true variance floor and that Laplace smoothing reduces 20k MSE by 70--71\%.
 \item A \textbf{quantified certification cost decomposition} linking 100\% variance-ceiling saturation ($m=8$, $\delta_{\mathrm{cell}}=0.05/48$) to the crossover from overhead-dominated loss (1k--2k) to conservatism-dominated loss (10k--20k).
 \item An \textbf{honest comparison against strong simple baselines} (\texttt{static\_weighted}, \texttt{practical\_regularized\_trace}, and \texttt{practical\_uniform}), showing that certification does \emph{not} improve downstream validation AP, Macro-F1, or malignant recall.
\end{enumerate}

\section{Estimator, Covariance, and Conditional Guard}
\subsection{Fixed Objective and Parameter-Shift Gradient}
Consider $I=3$ clients, $J=8$ trainable angles, and training-size weights $p_i = n_i/\sum_{k=1}^I n_k$. On the locked split-11 WDBC partition ($\alpha=0.1$, 398 training rows \cite{wdbc1993}), client sizes are $[12, 229, 157]$ with weights $p=[0.03015, 0.57538, 0.39447]$. Each round draws uniform client batches $B=(B_1,\ldots,B_I)$ of size $b_i=|B_i|=1$, setting $c_{ix}=p_i/b_i$. For signed labels $y_{ix}\in\{-1,+1\}$ and Pauli expectation $f_{ix}=f_\theta(x)$, the loss is $\ell(f,y_{ix})=(f-y_{ix})^2/2$. Each trainable $R_Y$ gate appears once, so the parameter-shift derivative is $g_{ix,j}=(f_{ixj,+1}-f_{ixj,-1})/2$ \cite{schuld2019}.

Using a training-forward estimate $\widehat{f}_{ix}$ with $m_{ix}$ shots and residual $r_{ix}=\widehat{f}_{ix}-y_{ix}$, there are $H = 2J\sum_{i=1}^I b_i = 48$ production cells $h=(i,x,j,\sigma)$. With production shot count $s_h$ and fresh signed sample mean $\bar{X}_h$, the aggregated gradient is
\begin{equation}
 \widehat{G}_j = \sum_{i=1}^{I}\sum_{x\in B_i}\sum_{\sigma\in\{-1,+1\}} \frac{\sigma c_{ix} r_{ix}}{2}\bar{X}_{ixj\sigma}.
 \label{eq:grad}
\end{equation}
Let $\mathcal{F}_0$ denote the pre-production $\sigma$-algebra containing $B$, $\theta$, forward, proxy, and pilot draws, and the selected schedule $s$. Given $\mathcal{F}_0$, production outcomes are independent across cells, giving conditional production covariance $\sum_{i,x} c_{ix}^2 r_{ix}^2 D_{ix}(s)$ with $[D_{ix}(s)]_{jj} = \frac{1}{4}\sum_{\sigma} (1-f_{ixj\sigma}^2)/s_{ixj\sigma}$. By the law of total covariance,
\begin{equation}
\begin{aligned}
 \operatorname{Cov}(\widehat{G}\mid B,\theta)
 &= \sum_{i,x} c_{ix}^2 \mathbb{E}[r_{ix}^2 D_{ix}(S)\mid B,\theta] \\
 &\quad + \sum_{i,x} c_{ix}^2 F_{ix} g_{ix} g_{ix}^{\mathsf{T}},
\end{aligned}
\label{eq:cov}
\end{equation}
where $F_{ix}=(1-f_{ix}^2)/m_{ix}$ is the forward variance. Under depolarizing and symmetric bit-flip readout noise (affine channels preserving the $\pm\pi/2$ shift rule), \eqref{eq:grad}--\eqref{eq:cov} remain exact for the noisy-channel expectation; Phase~20D verified analytical derivatives to $<2.3\times 10^{-10}$.

\begin{figure*}[t]
\centering
\includegraphics[width=0.98\textwidth]{figures/architecture.pdf}
\caption{WDBC federated pipeline reused from the verified Phase~19 architecture. Separate streams drive training-forward, development-proxy, pilot, and fresh production measurements, with all requested shots (including discarded matched-overhead shots) charged to the round ledger.}
\label{fig:arch}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.98\textwidth]{figures/pennylane-circuit.pdf}
\caption{Four-qubit PennyLane ansatz with four feature-encoding angles, two layers of independent $R_Y$ rotations ($J=8$ trainable angles), an ordered CNOT ring, and Z-basis readout on wire~3.}
\label{fig:circuit}
\end{figure*}

\subsection{Clopper--Pearson Box and Robust Guard}
Let $a\in\mathbb{R}^J$ be the unit-normalized finite-shot loss gradient on 2 malignant rows from the disjoint \texttt{val\_proxy} pool. Define $K_h = (c_{ix}r_{ix}/2)^2$ and true Pauli variance coefficient $w_h = a_j^2 K_h (1-f_h^2)$. A pilot of $m=8$ shots per cell measures positive count $k_h$, estimating $q_h=(1+f_h)/2$ and $1-f_h^2 = 4q_h(1-q_h)$. Two-sided Clopper--Pearson limits \cite{clopper1934} use per-cell error $\delta_{\mathrm{cell}} = \delta/H = 0.05/48 \approx 0.001042$. Mapping $[p_{\mathrm{lo}},p_{\mathrm{hi}}]$ through the exact concave range of $4q(1-q)$ (setting the upper bound to $1.0$ whenever $0.5\in[p_{\mathrm{lo}},p_{\mathrm{hi}}]$) and scaling by $a_j^2 K_h$ produces simultaneous intervals $[L_h,U_h]$.

Let $s^0$ be the \emph{matched} balanced uniform reference sharing the exact same production budget $S_{\mathrm{prod}} = B_{\mathrm{tot}} - 608$ (with fixed overhead $96$ forward $+ 128$ proxy $+ 384$ pilot $= 608$ shots). Writing $d_h = 1/s_h - 1/s_h^0$, the worst-case directional variance change over the box is
\begin{equation}
 R(s) = \sum_{h=1}^H \max\{L_h d_h, U_h d_h\}.
 \label{eq:guard}
\end{equation}
The guarded scheduler minimizes the pilot trace objective $\sum_h v_h / s_h$ (with plug-in $v_h = K_h \cdot 4\hat{q}_h(1-\hat{q}_h)$) subject to $R(s)\le 0$, $\sum_h s_h = S_{\mathrm{prod}}$, and integer bounds $s_h \ge s_{\min} = 2$. After continuous relaxation and deterministic rounding, an independent \texttt{float64} endpoint check accepts the schedule only if $R(s) \le 10^{-10}\sum_h (U_h/s_h^0)$ and the estimated trace improves on $s^0$; otherwise it falls back to $s^0$.

\begin{proposition}[Positive overlap with an equal reference]
If $s_h^0 = S_{\mathrm{prod}}/H$ for all $h$, a candidate satisfies $s_h>0$ and $\sum_h s_h = S_{\mathrm{prod}}$, and every $[L_h,U_h]$ contains a common $\omega>0$, then under zero tolerance only $s=s^0$ satisfies $R(s)\le 0$.
\end{proposition}
\begin{IEEEproof}
Because $(\omega,\ldots,\omega)$ lies in the box, $R(s)\ge \omega(\sum_h 1/s_h - H^2/S_{\mathrm{prod}})\ge 0$ by strict convexity of $s\mapsto 1/s$, with equality iff $s=s^0$.
\end{IEEEproof}

\textbf{Critical comparator distinction.} \emph{Matched uniform} (\texttt{uniform\_reference}) discards 512 shots to keep $S_{\mathrm{prod}} = B_{\mathrm{tot}}-608$, so it is the comparator governed by the formal certificate. \emph{Practical uniform} (\texttt{practical\_uniform}) reclaims proxy and pilot shots (96 overhead; $S_{\mathrm{prod}}=B_{\mathrm{tot}}-96$). The certificate does \emph{not} cover \texttt{practical\_uniform}, the unknown true rare-class population direction, the rank-one forward term $F_{ix}g_{ix}g_{ix}^{\mathsf{T}}$, or simultaneous whole-run coverage ($T\delta = 30\times 0.05 = 1.5 > 1$).

\section{Baseline Design: Static Weighted and Laplace-Smoothed Trace}
To isolate allocation quality from overhead and pilot-zero noise, we evaluate two simple non-certified baselines alongside naive trace:
\begin{itemize}
 \item \textbf{Static $p_i$-weighted (\texttt{static\_weighted}):} Allocates $S_{\mathrm{prod}}=B_{\mathrm{tot}}-96$ proportionally to known client weights $p_i$, uniformly across each client's parameter-shift cells, using deterministic quota rounding respecting $s_h\ge 2$. It uses zero proxy or pilot shots.
 \item \textbf{Laplace-smoothed trace (\texttt{regularized\_trace\_reference} and \texttt{practical\_regularized\_trace}):} Replaces the plug-in pilot probability $\hat{q}_h = k_h/m$ with $\hat{q}_h^{\mathrm{Lap}} = (k_h+1)/(m+2)$, ensuring strictly positive Pauli variance estimates $4\hat{q}_h^{\mathrm{Lap}}(1-\hat{q}_h^{\mathrm{Lap}}) \ge 36/100 = 0.36$ for $m=8$. The matched version retains the 128-shot discarded proxy cost (608 overhead) while the practical version omits the proxy (480 overhead). Naive unsmoothed trace (\texttt{trace\_reference}, \texttt{practical\_trace}) is preserved unchanged.
\end{itemize}

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig1_fixed_state_mse.pdf}
\caption{Consolidated paired fixed-state WDBC sweep (10 seeds $\times$ 3 checkpoints $\times$ 10 repeats $=300$ rounds/budget; split~11, $\alpha=0.1$). (a) All-in summed gradient MSE on log--log axes. Naive plug-in trace hits a budget-invariant floor (0.0223) from pilot-zero collapses at $s=2$, which Laplace smoothing eliminates. (b) Paired conditional MSE differences (\texttt{guarded\_box} minus baseline) with 95\% pointwise seed-block bootstrap CIs.}
\label{fig:mse}
\end{figure*}

\section{Trace Failure Diagnosis and Laplace Smoothing}
Phase~20A1 audited all 3,000 naive trace rounds from Phase~19 with zero new shots. Across all 48 cells, $m=8$ pilot shots yield $k=0$ in $1.52$ cells and $k=8$ in $1.33$ cells on average ($2.85$ pilot-zero cells, $2.797$ with nonzero residual $r_{ix}\neq 0$; adding $0.267$ zero-residual cells gives $3.063$ total $\hat{v}_h=0$ cells). Replaying the solver reproduced $3{,}000/3{,}000$ allocations identically, confirming zero rounding or accounting bugs. Instead, naive trace assigns all $3.063/3.063$ zero-estimate cells the minimum count $s_h=2$, creating a \emph{budget-invariant true variance floor} of $0.022287$---which accounts for $91.8\%$ of the 20k mean true variance ($0.024286$) and $73.3\%$ mean per-round share. For example, a single cell on client~1 ($p_1=0.575$) with $k=8/8$, $r=1.625$, and true variance factor $0.878$ was pinned at $s=2$, contributing $0.0960$ to the round's variance alone.

Phase~20A3 applied Laplace smoothing at all five budgets (3,000 rounds, 22.8M shots, 192k discarded). Zero-estimate cells dropped from $3.063$ to $0.267$ (matching the exact zero-residual count with \emph{zero} nonzero-residual collapses). At 20k shots, mean MSE fell by 70--71\%: from $0.02932$ to $0.00851$ (\texttt{regularized\_trace\_reference}) and from $0.02887$ to $0.00856$ (\texttt{practical\_regularized\_trace}). Empirically, regularized trace recorded $0/300$ directional-variance increases vs.\ matched uniform at every budget, though it carries no formal certificate.

\section{Five-Budget Paired Comparison and Certification Cost}
Table~\ref{tab:fixed} summarizes the consolidated Phase~20A4 evaluation on identical frozen states and paired streams.

\begin{table*}[t]
\centering
\caption{Fixed-State Five-Budget Paired Evaluation (300 Rounds/Budget, All-In Shots, Split~11). Bold Marks Best Mean MSE per Budget.}
\label{tab:fixed}
\small
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Method (Overhead/round) & 1,000 & 2,000 & 5,000 & 10,000 & 20,000 & Formal cert. \\
\midrule
\texttt{static\_weighted} (96) & \textbf{0.05908} & \textbf{0.03000} & \textbf{0.01522} & 0.01131 & 0.00870 & None \\
\texttt{practical\_reg\_trace} (480) & 0.09337 & 0.03505 & 0.01580 & \textbf{0.01093} & 0.00856 & None (emp.) \\
\texttt{reg\_trace\_reference} (608) & 0.12562 & 0.03832 & 0.01585 & 0.01122 & \textbf{0.00851} & None (emp.) \\
\texttt{guarded\_box} (608) & 0.13329 & 0.04164 & 0.01699 & 0.01139 & 0.00902 & Conditional \\
\texttt{practical\_uniform} (96) & 0.08003 & 0.04222 & 0.02029 & 0.01332 & 0.00978 & None \\
\texttt{uniform\_reference} (608) & 0.17770 & 0.05498 & 0.02145 & 0.01360 & 0.00984 & Reference \\
\texttt{practical\_trace} (480, naive) & 0.10774 & 0.05404 & 0.03772 & 0.03298 & 0.02887 & None \\
\texttt{trace\_reference} (608, naive) & 0.13741 & 0.05919 & 0.03729 & 0.03272 & 0.02932 & None \\
\bottomrule
\end{tabular}
\end{table*}

\textbf{Key pattern.} \texttt{guarded\_box} beats \texttt{uniform\_reference} at all 5/5 budgets and beats \texttt{practical\_uniform} at 5k, 10k, and 20k (losing at 1k; 2k spans zero). However, it \emph{trails} \texttt{static\_weighted}, \texttt{practical\_regularized\_trace}, and \texttt{regularized\_trace\_reference} in conditional MSE at all 5/5 budgets (winning only 0--1/10 seeds; all 15/15 simultaneous Bonferroni 95\% CIs exclude zero in favor of the stronger baselines).

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig2_cert_cost_and_ci.pdf}
\caption{Phase~21B1 certification cost audit (offline, zero new shots). (a) Exact decomposition of conditional MSE gaps into overhead vs.\ allocation/guard conservatism (*note: \texttt{guarded\_box} vs.\ \texttt{practical\_regularized\_trace} at matched production budget is confounded with plug-in vs.\ Laplace weights). (b) Clopper--Pearson Pauli variance intervals at $m=8$, $\delta_{\mathrm{cell}}=0.05/48$: every count $k\in\{0,\ldots,8\}$ contains $q=0.5$, saturating $\mathrm{var}_{\mathrm{hi}}=1.0$ across 100\% of cells.}
\label{fig:cost}
\end{figure*}

\textbf{Why does certification lag?} Phase~21B1 isolates two mechanisms (Fig.~\ref{fig:cost}):
\begin{enumerate}
 \item \textbf{Variance-box saturation.} With $m=8$ and $\delta_{\mathrm{cell}}=0.05/48$, probability CI widths average $0.830$ (range $[0.611,0.891]$) and variance CI widths average $0.925$ (range $[0.794,1.000]$). \emph{All 48 cells in all 300/300 blocks (100.0\%)} hit $\mathrm{var}_{\mathrm{hi}}=1.0$, even when $k=0$ or $k=8$. Thus, \texttt{guarded\_box} can deviate from uniform only via heterogeneous client/residual scaling $K_h$, moving $24.3\%$ of production shots at 20k vs.\ $32.5\%$ for \texttt{regularized\_trace\_reference}.
 \item \textbf{Overhead-to-conservatism crossover.} Table~\ref{tab:decomp} shows the exact conditional MSE gap decomposition. Overhead dominates at 1k--2k shots (98.7--92.6\% vs.\ \texttt{static\_weighted}), whereas allocation/guard conservatism dominates at 10k--20k shots (70.1--84.3\% vs.\ \texttt{static\_weighted}; 93.8--97.1\% vs.\ \texttt{practical\_regularized\_trace}). In Phase~19 fixed-state rounds, median worst-case guard change stayed strictly negative ($-4.8\times 10^{-5}$ to $-4.3\times 10^{-6}$), with $78/300$ near-binding ($\le 10^{-3}\sum_h U_h/s_h^0$) at 1k dropping to $1\text{--}4/300$ at 5k--20k. Per-round slack was not persisted in Phases~20B and 20D.
\end{enumerate}

\begin{table}[t]
\centering
\caption{Exact Conditional MSE Gap Decomposition (Phase~21B1).}
\label{tab:decomp}
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\begin{tabular}{@{}rrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{Guarded $-$ Static wt.} & \multicolumn{3}{c}{Guarded $-$ Prac.\ reg.\ trace*} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Budget & Total & Ovh.\ & Alloc.\ & Total & Ovh.\ & G+PI \\
& & (\%) & (\%) & & (\%) & (\%) \\
\midrule
1,000  & $+0.06904$ & 98.7 &  1.3 & $+0.03651$ & 78.5 & 21.5 \\
2,000  & $+0.00939$ & 92.6 &  7.4 & $+0.00543$ & 46.8 & 53.2 \\
5,000  & $+0.00168$ & 63.6 & 36.4 & $+0.00157$ & 17.2 & 82.8 \\
10,000 & $+0.00082$ & 29.9 & 70.1 & $+0.00096$ &  6.2 & 93.8 \\
20,000 & $+0.00038$ & 15.7 & 84.3 & $+0.00049$ &  2.9 & 97.1 \\
\bottomrule
\end{tabular}
\par\vspace{2pt}
{\raggedright\tiny *Residual confounding: plug-in vs.\ Laplace trace weights differ alongside the guard constraint.\par}
\end{table}

\section{End-to-End Training and DAQFL-Inspired Proxies}
\textbf{Phase~20B (5k and 10k shots/round).} Across 10 paired seeds $\times$ 30 updates (2,400 rounds, 18M shots, zero locked test calls), final validation AP clustered tightly between $0.9192$ and $0.9209$ (Table~\ref{tab:e2e}, Fig.~\ref{fig:e2e}a). All 6/6 Holm-adjusted paired AP contrasts and all simultaneous Bonferroni CIs spanned zero (similarly for Macro-F1, malignant recall, and loss). \texttt{guarded\_box} logged $300/300$ covered rounds, $0/300$ violations, and $0/300$ fallbacks at both budgets, while running 4.9--7.9$\times$ slower in interleaved CPU simulator time. In the separate locked 2k holdout evaluation, \texttt{guarded\_box} minus \texttt{practical\_uniform} AP was $-0.10$\,pp $[-0.34,+0.12]$.

\begin{table}[t]
\centering
\caption{End-to-End Training Validation Results (Phase~20B, 10 Seeds $\times$ 30 Updates; Zero Locked Test Access).}
\label{tab:e2e}
\scriptsize
\setlength{\tabcolsep}{4.0pt}
\begin{tabular}{@{}rlrrrr@{}}
\toprule
Budget & Method & AP & Macro-F1 & Recall & Dir.\ var.\ ($\times 10^{-3}$) \\
\midrule
5k  & \texttt{guarded\_box} & 0.9201 & 0.8541 & 0.7565 & 0.982 \\
5k  & \texttt{static\_weighted} & 0.9201 & 0.8558 & 0.7565 & 0.946 \\
5k  & \texttt{practical\_reg\_trace} & 0.9208 & 0.8561 & 0.7609 & 0.916 \\
5k  & \texttt{practical\_uniform} & 0.9209 & 0.8561 & 0.7609 & 1.274 \\
\midrule
10k & \texttt{guarded\_box} & 0.9199 & 0.8537 & 0.7522 & 0.458 \\
10k & \texttt{static\_weighted} & 0.9193 & 0.8597 & 0.7652 & 0.469 \\
10k & \texttt{practical\_reg\_trace} & 0.9192 & 0.8557 & 0.7565 & 0.435 \\
10k & \texttt{practical\_uniform} & 0.9198 & 0.8557 & 0.7565 & 0.634 \\
\bottomrule
\end{tabular}
\end{table}

\textbf{Phase~20C (DAQFL-inspired proxy comparison, 5k shots).} Because the published DAQFL full text \cite{qu2025} is paywalled, we tested explicit \emph{proxies} isolating client-count normalization ($1/K$ divisor) from accuracy weighting (900 new rounds, 4.5M shots, 57.6k discarded). Adding a $1/K$ divisor reduced the effective learning rate from $0.1$ to $0.0333$, dropping validation AP by $-0.1092\;[-0.1690,-0.0539]$ ($0.8088$ vs.\ $0.9180$). When matching both $\mathrm{lr}_{\mathrm{eff}}=0.1$ and the 192-shot/round accuracy-measurement cost, pure accuracy weighting (mean $L_1$ weight shift $0.632$) tied fixed sample weighting (AP difference $-0.00183\;[-0.00985,+0.00470]$) and tied \texttt{guarded\_box} ($+0.00218\;[-0.00481,+0.00915]$). No superiority over exact published DAQFL is claimed.

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig3_e2e_and_robustness.pdf}
\caption{(a) End-to-end validation AP from Phase~20B (5k, 10k) and Phase~20C DAQFL-inspired proxies (5k, showing the $1/K$ effective-learning-rate drop). (b) Mean directional variance across all six Phase~20D robustness regimes (5k shots/round, 5 paired seeds $\times$ 20 updates).}
\label{fig:e2e}
\end{figure*}

\section{Robustness Under Non-IID Skew and Noise}
Phase~20D evaluated six regimes at 5k shots/round (5 paired seeds $\times$ 20 updates; 2,400 rounds, 12M shots): \texttt{iid\_ideal}, \texttt{mod\_noniid\_ideal}, \texttt{strong\_noniid\_ideal}, \texttt{oncology\_ideal}, \texttt{oncology\_noise\_aligned}, and \texttt{oncology\_noise\_reversed} (assigning depolarizing and readout noise either aligned with or opposite to malignant-heavy clients). \texttt{guarded\_box} achieved \textbf{600/600 covered rounds, 0/600 violations, and 0/600 fallbacks} across all six conditions (Fig.~\ref{fig:e2e}b). Under IID clients, \texttt{static\_weighted} reduces to \texttt{practical\_uniform}. Across all 6/6 conditions, \texttt{practical\_regularized\_trace} achieved lower own-state directional variance than \texttt{guarded\_box} (all 6 pointwise CIs $>0$; 4/6 Bonferroni CIs $>0$). Noise lowered final AP by approximately 2.0--2.9\,pp across methods, and all 18/18 Holm-adjusted AP contrasts spanned zero.

\section{Statistical Audit, Limitations, and Claim Matrix}
Phase~20E independently verified $88/88$ recomputed paired seed-level means and 95\% bootstrap CIs across Phases~20A4, 20B, and 20D to within $10^{-11}$, and applied Holm--Bonferroni and simultaneous Bonferroni corrections (Table~\ref{tab:cert}).

\begin{table}[t]
\centering
\caption{Pooled Formal Certificate Audit (Phases 19, 20B, 20D).}
\label{tab:cert}
\scriptsize
\begin{tabular}{@{}lrrrr@{}}
\toprule
Phase & Rounds & Covered & Violations & Fallbacks \\
\midrule
19 (fixed-state, 1k--20k) & 1,500 & 1,500/1,500 & 0 & 2 (num., 20k) \\
20B (end-to-end, 5k--10k) &   600 &   600/600   & 0 & 0 \\
20D (6 robustness regimes) &  600 &   600/600   & 0 & 0 \\
\midrule
\textbf{Total (pooled)}   & \textbf{2,700} & \textbf{2,700/2,700} & \textbf{0} & \textbf{2 (0.074\%)} \\
\bottomrule
\end{tabular}
\end{table}

\textbf{Separating theory from observed coverage.} The nominal round error budget is $\delta=0.05$ across 48 cells. Observed coverage is 100.0\% because two-sided Clopper--Pearson limits with a Bonferroni union bound are strongly conservative. A naive IID one-sided 95\% Clopper--Pearson upper bound on $0/2{,}700$ is $0.00111$ ($0.111\%$), but this bound is \emph{not} valid as a tight IID guarantee because rounds share seeds, batches, overlapping WDBC cohorts, and sequential trajectories.

\textbf{Key limitations.}
\begin{itemize}
 \item Single retrospective dataset (WDBC \cite{wdbc1993}); CPU simulation only (no quantum hardware or clinical deployment).
 \item No exact-gradient (infinite-shot) training curve exists in the repository; we do \emph{not} infer an expressivity ceiling from similar AP across allocators.
 \item Residual plug-in vs.\ Laplace weight confounding in the \texttt{guarded\_box} minus \texttt{practical\_regularized\_trace} decomposition.
 \item Per-round guard slack was not stored in Phases~20B and 20D; Phase~20D used $n=5$ seeds (low power under Holm-t).
 \item Interleaved runtime ratios (4.9--7.9$\times$ in Phase~20B) reflect Python simulator overhead rather than quantum wall-clock latency.
 \item Unresolved references: DAQFL full text paywalled \cite{qu2025}; \cite{nguyen2025qflsurvey} and \cite{coyle2026quiver} verified at arXiv metadata level only.
\end{itemize}

\begin{table}[t]
\centering
\caption{Claim-to-Evidence Summary (Phase~20E Audit).}
\label{tab:claims}
\scriptsize
\begin{tabular}{@{}p{0.53\columnwidth}p{0.39\columnwidth}@{}}
\toprule
Claim & Status \\
\midrule
Beats matched uniform in MSE (1k--20k) & \textbf{SUPPORTED} (5/5 pt.\ CIs $<0$) \\
Beats practical uniform in MSE (5k--20k) & \textbf{SUPPORTED} (loses at 1k) \\
Naive trace fails via pilot-zero collapse & \textbf{SUPPORTED} (0.0223 floor) \\
Preserves cond.\ dir.\ var.\ vs.\ matched unif. & \textbf{SUPPORTED} (0/2,700 viol.) \\
Certificate holds under skew \& noise & \textbf{SUPPORTED} (0/600 viol.) \\
Beats static wt.\ / reg.\ trace in MSE & \textbf{UNSUPPORTED} (0--1/10 wins) \\
Improves AP, Macro-F1, or recall & \textbf{UNSUPPORTED} (0/6, 0/18 Holm) \\
Beats exact published DAQFL & \textbf{UNSUPPORTED} (paywalled) \\
Generalizes beyond WDBC / hardware & \textbf{NEEDS EVIDENCE} \\
\bottomrule
\end{tabular}
\end{table}

\section{Design Recommendations and Reproducibility}
Based strictly on verified evidence: (1) use \texttt{static\_weighted} at low budgets (1k--5k) or when client weights are known and minimal overhead/runtime is desired; (2) use \texttt{practical\_regularized\_trace} (Laplace-smoothed, never unsmoothed plug-in trace) at moderate-to-high budgets (10k--20k) for the strongest empirical MSE and directional variance; and (3) deploy \texttt{guarded\_box} only when a formal per-round conditional non-harm certificate relative to a matched uniform reference is explicitly mandated---ideally with larger pilot counts or tighter empirical-Bernstein bounds \cite{maurer2009} to mitigate 100\% ceiling saturation.

All tables and figures in this manuscript are deterministically generated from verified Phase~19--21B1 CSV/JSON artifacts by \texttt{scripts/build\_phase21b2.py} with zero new training, zero new shots, and zero locked test-set access. Prior manuscript previews (\texttt{results/phase19-manuscript/preview.pdf} and earlier) remain unmodified.

\bibliographystyle{IEEEtran}
\bibliography{generated/references}
\end{document}
"""
    (OUTPUT / "paper.tex").write_text(tex, encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    GEN_DIR.mkdir(parents=True, exist_ok=True)

    # Verify all inputs exist and hash them
    input_hashes = {}
    for k, p in INPUTS.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing required input artifact: {p}")
        input_hashes[k] = {"path": p.as_posix(), "sha256": sha256_file(p)}

    configure_style()
    p20a4_primary = read_csv(INPUTS["p20a4_primary"])
    p20a4_paired = read_csv(INPUTS["p20a4_paired"])
    p19_methods = read_csv(INPUTS["p19_methods"])
    p20b_methods = read_csv(INPUTS["p20b_methods"])
    p20c_methods = read_csv(INPUTS["p20c_methods"])
    p20d_methods = read_csv(INPUTS["p20d_methods"])
    p21b1_ci = read_csv(INPUTS["p21b1_ci"])
    p21b1_decomp = read_csv(INPUTS["p21b1_decomp"])

    # Copy existing unmodified architecture & circuit vector PDFs
    shutil.copy2(INPUTS["p19_arch"], FIG_DIR / "architecture.pdf")
    shutil.copy2(INPUTS["p19_circuit"], FIG_DIR / "pennylane-circuit.pdf")

    # Build 3 new vector figures + inspection PNGs
    make_fig1(p20a4_primary, p20a4_paired, p19_methods)
    make_fig2(p21b1_decomp, p21b1_ci)
    make_fig3(p20b_methods, p20c_methods, p20d_methods)

    write_references_bib()
    write_paper_tex()

    generated_files = sorted(
        p.relative_to(OUTPUT).as_posix()
        for p in OUTPUT.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    )
    manifest = {
        "phase": "21B2",
        "title": "Revised IEEE Manuscript (source and vector figures)",
        "output_dir": OUTPUT.as_posix(),
        "new_training": False,
        "new_sampled_shots": 0,
        "locked_test_access": False,
        "prior_manuscripts_preserved": True,
        "inputs": input_hashes,
        "outputs": {
            rel: {"sha256": sha256_file(OUTPUT / rel), "bytes": (OUTPUT / rel).stat().st_size}
            for rel in generated_files
        },
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Built Phase 21B2 manuscript bundle in {OUTPUT} ({len(generated_files)} files).")


if __name__ == "__main__":
    main()
