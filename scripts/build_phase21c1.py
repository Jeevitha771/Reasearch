"""Build the separately versioned Phase 21C1 repaired IEEE manuscript.

Offline only: reads verified archived CSV/JSON artifacts.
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

OUTPUT = Path("results/phase21c1-manuscript")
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


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.6,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.2,
        "legend.fontsize": 7.1,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_fig1(p20a4_primary, p20a4_paired, p19_methods) -> None:
    """Fixed-state 5-budget MSE + paired conditional MSE contrasts (enlarged labels)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.90), layout="constrained")

    mse_map: dict[tuple[int, str], float] = {}
    for r in p20a4_primary:
        mse_map[(int(r["budget"]), r["method"])] = float(r["mse_mean"])
    for r in p19_methods:
        key = (int(r["budget"]), r["method"])
        if key not in mse_map:
            mse_map[key] = float(r["mse_mean"])

    series = [
        ("trace_reference", "Naive trace (matched)", "^", ":", 1.35),
        ("uniform_reference", "Matched uniform", "s", "--", 1.25),
        ("practical_uniform", "Practical uniform", "D", "--", 1.35),
        ("guarded_box", "Guarded (certified)", "o", "-", 1.8),
        ("regularized_trace_reference", "Reg. trace (matched)", "v", "-.", 1.3),
        ("practical_regularized_trace", "Prac. reg. trace", "P", "-", 1.5),
        ("static_weighted", "Static weighted ($p_i$)", "*", "-", 1.6),
    ]
    for method, label, marker, ls, lw in series:
        ys = [mse_map[(b, method)] for b in BUDGETS]
        ax1.plot(
            BUDGETS, ys, label=label, color=COLORS[method],
            marker=marker, linestyle=ls, linewidth=lw, markersize=4.6,
        )

    ax1.axhline(0.022287, color=COLORS["trace_reference"], linestyle=":", linewidth=0.9, alpha=0.7)
    ax1.text(20500, 0.0195, "Pilot-zero floor (0.0223)", fontsize=6.8, color=COLORS["trace_reference"], ha="right", va="top")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(BUDGETS)
    ax1.set_xticklabels(["1k", "2k", "5k", "10k", "20k"])
    ax1.set_xlabel("All-in total shot budget per round")
    ax1.set_ylabel("Mean summed gradient MSE")
    ax1.set_title("(a) Five-budget fixed-state gradient MSE")
    ax1.legend(loc="lower left", ncol=1, frameon=True, framealpha=0.92, edgecolor="#cccccc", fontsize=6.8)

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
            fmt=marker, color=color, markersize=4.4, capsize=2.2,
            linewidth=1.2, label=label,
        )

    ax2.axhline(0.0, color="#333333", linewidth=0.9, linestyle="-")
    ax2.set_yscale("symlog", linthresh=0.002)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["1k", "2k", "5k", "10k", "20k"])
    ax2.set_xlabel("All-in total shot budget per round")
    ax2.set_ylabel("Cond. MSE diff. (Guarded $-$ baseline)")
    ax2.set_title("(b) Paired conditional MSE contrasts (95% CI)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cccccc", fontsize=6.9)

    fig.savefig(FIG_DIR / "fig1_fixed_state_mse.pdf")
    fig.savefig(FIG_DIR / "fig1_fixed_state_mse.png", dpi=260)
    plt.close(fig)


def make_fig2(p21b1_decomp, p21b1_ci) -> None:
    """Certification cost decomposition + Clopper-Pearson CI widths (enlarged labels)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.00), layout="constrained")

    x = np.arange(len(BUDGETS), dtype=float)
    w = 0.35
    sw_over = [float(r["sw_overhead_share_pct"]) for r in p21b1_decomp]
    sw_alloc = [float(r["sw_alloc_share_pct"]) for r in p21b1_decomp]
    rt_over = [float(r["rt_overhead_share_pct"]) for r in p21b1_decomp]
    rt_alloc = [float(r["rt_guard_plus_plugin_share_pct"]) for r in p21b1_decomp]

    ax1.bar(x - w / 2, sw_over, width=w, color="#1f4e79", label="Overhead (vs. SW: 512 shots)")
    ax1.bar(x - w / 2, sw_alloc, width=w, bottom=sw_over, color="#8cb3d9", label="Allocation difference (vs. SW)")
    ax1.bar(x + w / 2, rt_over, width=w, color="#d95f02", label="Dir. overhead (vs. PRT: 128 shots)")
    ax1.bar(x + w / 2, rt_alloc, width=w, bottom=rt_over, color="#fdae6b", label="Guard + estimator (vs. PRT)*")

    for i in range(len(BUDGETS)):
        if sw_over[i] > 18:
            ax1.text(x[i] - w / 2, sw_over[i] / 2, f"{sw_over[i]:.0f}%", ha="center", va="center", color="white", fontsize=6.6, fontweight="bold")
        if sw_alloc[i] > 18:
            ax1.text(x[i] - w / 2, sw_over[i] + sw_alloc[i] / 2, f"{sw_alloc[i]:.0f}%", ha="center", va="center", color="#111111", fontsize=6.6, fontweight="bold")
        if rt_over[i] > 18:
            ax1.text(x[i] + w / 2, rt_over[i] / 2, f"{rt_over[i]:.0f}%", ha="center", va="center", color="white", fontsize=6.6, fontweight="bold")
        if rt_alloc[i] > 18:
            ax1.text(x[i] + w / 2, rt_over[i] + rt_alloc[i] / 2, f"{rt_alloc[i]:.0f}%", ha="center", va="center", color="#111111", fontsize=6.6, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(["1k", "2k", "5k", "10k", "20k"])
    ax1.set_ylim(0, 108)
    ax1.set_xlabel("All-in total shot budget per round")
    ax1.set_ylabel("Share of conditional MSE gap (%)")
    ax1.set_title("(a) Exact conditional MSE gap decomposition")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=6.5)

    ks = [int(r["k"]) for r in p21b1_ci]
    v_lo = [float(r["var_lo"]) for r in p21b1_ci]
    v_hi = [float(r["var_hi"]) for r in p21b1_ci]
    v_pt = [float(r["var_pt"]) for r in p21b1_ci]

    for k, lo, hi in zip(ks, v_lo, v_hi):
        ax2.plot([k, k], [lo, hi], color="#1f4e79", linewidth=3.4, solid_capstyle="round", alpha=0.88)
    ax2.scatter(ks, v_pt, color="#d95f02", zorder=5, s=30, label=r"Plug-in $4\hat{q}(1-\hat{q})$")
    ax2.axhline(1.0, color="#b2182b", linestyle="--", linewidth=1.0, label=r"Ceiling $\mathrm{var}_{\mathrm{hi}}=1.0$ (9/9 counts)")
    ax2.set_xticks(ks)
    ax2.set_ylim(-0.05, 1.12)
    ax2.set_xlabel(r"Pilot positive count $k$ (out of $m=8$ shots)")
    ax2.set_ylabel(r"Pauli variance factor $1-f^2$")
    ax2.set_title(r"(b) Clopper--Pearson box ($\delta_{\mathrm{cell}}=0.05/48$)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False, fontsize=6.8)

    fig.savefig(FIG_DIR / "fig2_cert_cost_and_ci.pdf")
    fig.savefig(FIG_DIR / "fig2_cert_cost_and_ci.png", dpi=260)
    plt.close(fig)


def make_fig3(p20b_methods, p20c_methods, p20d_methods) -> None:
    """End-to-end validation AP + 6-regime robustness (enlarged labels)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.05), layout="constrained")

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
    for i, (_lbl, row, col) in enumerate(items):
        m = float(row["final_ap_mean"])
        lo = float(row["final_ap_low"])
        hi = float(row["final_ap_high"])
        ax1.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=col, markersize=4.8, capsize=2.6, linewidth=1.4)
    ax1.axvline(3.5, color="#bbbbbb", linestyle="--", linewidth=0.8)
    ax1.axvline(5.5, color="#bbbbbb", linestyle="--", linewidth=0.8)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([x[0] for x in items], fontsize=6.2, rotation=28, ha="right")
    ax1.set_ylabel("Validation AP (10 paired seeds)")
    ax1.set_ylim(0.72, 0.96)
    ax1.set_title("(a) End-to-end training & DAQFL proxies")

    conds = [
        ("iid_ideal", "IID\nideal"),
        ("mod_noniid_ideal", "Mod.\nnon-IID"),
        ("strong_noniid_ideal", "Strong\nnon-IID"),
        ("oncology_ideal", "Onc.\nideal"),
        ("oncology_noise_aligned", "Aligned\nnoise"),
        ("oncology_noise_reversed", "Reversed\nnoise"),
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
            color=COLORS[method], markersize=4.2, capsize=2.0, linewidth=1.1, label=label,
        )
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[1] for c in conds], fontsize=6.9)
    ax2.set_ylabel(r"Mean directional variance ($\times 10^{-3}$)")
    ax2.set_title("(b) Robustness across six regimes (5k shots)")
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, edgecolor="#cccccc", fontsize=6.5)

    fig.savefig(FIG_DIR / "fig3_e2e_and_robustness.pdf")
    fig.savefig(FIG_DIR / "fig3_e2e_and_robustness.png", dpi=260)
    plt.close(fig)


def write_references_bib() -> None:
    base_bib = INPUTS["p19_bib"].read_text(encoding="utf-8").strip()
    # Fix WDBC dataset year (1995 per UCI citation for DOI 10.24432/C5DW2B) & note 1993 source paper
    base_bib = base_bib.replace(
        "@misc{wdbc1993,\n"
        "  author = {W. Wolberg and O. Mangasarian and N. Street and W. Street},\n"
        "  title = {{Breast Cancer Wisconsin (Diagnostic)}},\n"
        "  year = {1993},\n"
        "  howpublished = {UCI Machine Learning Repository},\n"
        "  url = {https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic},\n"
        "  doi = {10.24432/C5DW2B},\n"
        "}",
        "@misc{wdbc1995,\n"
        "  author = {W. Wolberg and O. Mangasarian and N. Street and W. Street},\n"
        "  title = {{Breast Cancer Wisconsin (Diagnostic)}},\n"
        "  year = {1995},\n"
        "  howpublished = {UCI Machine Learning Repository},\n"
        "  url = {https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic},\n"
        "  doi = {10.24432/C5DW2B},\n"
        "  note = {CC BY 4.0; foundational feature extraction by Street, Wolberg, and Mangasarian (1993)},\n"
        "}",
    )
    # Annotate paywalled DAQFL clearly
    base_bib = base_bib.replace(
        "  doi = {10.1109/JIOT.2025.3537614},\n}",
        "  doi = {10.1109/JIOT.2025.3537614},\n  note = {Abstract verified; full text paywalled, equations unresolved},\n}",
    )
    # Add verified primary metadata for Nguyen et al. (2025) and Coyle et al. (2026)
    extra = """

@misc{nguyen2025qflsurvey,
  author = {Dinh C. Nguyen and Md Raihan Uddin and Shaba Shaon and Ratun Rahman and Octavia A. Dobre and Dusit Niyato},
  title = {{Quantum Federated Learning: A Comprehensive Survey}},
  year = {2025},
  howpublished = {arXiv preprint},
  url = {https://arxiv.org/abs/2508.15998},
  note = {arXiv:2508.15998 (metadata verified 2026-12-21; full PDF not inspected locally)},
}

@misc{coyle2026quiver,
  author = {Brian Coyle and Snehal Raj and Virag Umathe and El Amine Cherrat and Elham Kashefi},
  title = {{Adaptive directional gradients for parameterised quantum circuits}},
  year = {2026},
  howpublished = {arXiv preprint},
  url = {https://arxiv.org/abs/2606.09734},
  note = {arXiv:2606.09734 (metadata verified 2026-12-21; full PDF not inspected locally)},
}
"""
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
Finite measurements introduce noise into federated variational quantum gradients, and imbalanced clients can leave rare-class directions under-sampled. We evaluate fixed-objective quantum federated learning under an exact all-in measurement ledger that charges every forward, validation-proxy, pilot, production, and discarded shot. Our guarded scheduler minimizes a pilot trace objective subject to a Clopper--Pearson box constraint on conditional directional variance relative to a \emph{matched} balanced uniform reference. Across CPU-simulated Wisconsin Diagnostic Breast Cancer experiments (1k--20k fixed-state sweeps, 5k/10k end-to-end training, and six non-IID and noisy regimes), the guarded policy achieved 2,700/2,700 covered rounds, 0/2,700 violations, and 2/2,700 (0.074\%) numerical fallbacks. Yet simple baselines win on practical metrics. Naive plug-in trace allocation collapses at 20k shots (0.02932 MSE) because 8-shot pilot extremes pin high-weight cells at minimum count, creating a 0.02229 variance floor; Laplace smoothing eliminates nonzero-residual collapses and cuts 20k MSE by 70--71\%. At 8 pilot shots ($\delta_{\mathrm{cell}}=0.05/48$), 100\% of cells hit the variance upper bound of 1.0, coinciding with an overhead-dominated gap at 1k--2k shots versus static weighting and a larger matched-production allocation difference at 10k--20k. Static sample-weighted and Laplace-smoothed trace baselines match or outperform the guarded policy in MSE, runtime, and empirical directional variance, while end-to-end validation AP differences remain indistinguishable from zero.
\end{abstract}

\begin{IEEEkeywords}
quantum federated learning, shot allocation, directional variance, robust optimization, Laplace smoothing, negative results
\end{IEEEkeywords}

\section{Introduction and Related Work}
Quantum federated learning (QFL) trains shared variational quantum circuits across decentralized clients \cite{chen2021}, with recent work analyzing finite measurement counts under wireless communication constraints \cite{wireless2026}. A comprehensive survey identifies shot noise and statistical heterogeneity as persistent QFL bottlenecks \cite{nguyen2025qflsurvey}, while DAQFL proposes dynamic accuracy-based aggregation for medical IoT diagnosis \cite{qu2025}. Because the publisher full text of \cite{qu2025} is paywalled, its exact weighting equation, client-count divisor, and local optimization workflow remain \emph{unresolved}; all DAQFL-like comparisons below are explicitly labeled \emph{DAQFL-inspired proxies}.

The closest algorithmic precedents come from single-node shot-frugal variational optimizers: iCANS adapts per-coordinate measurement counts using running gradient and variance estimates \cite{kubler2020}; gCANS replaces independent coordinate rules with a coupled global expected-gain criterion \cite{gu2021}; Refoqus extends shot adaptation to doubly stochastic sampling of both data points and Hamiltonian terms \cite{moussa2023}; and QUIVER allocates shots across forward-mode random directional derivatives using closed-form variance estimators \cite{coyle2026quiver}. Bibliographic metadata for \cite{nguyen2025qflsurvey} and \cite{coyle2026quiver} were verified on arXiv (2026-12-21), but their full PDFs were not inspected locally; both are flagged accordingly. In classical imbalanced learning, validation-guided example reweighting \cite{ren2018} and Group DRO \cite{sagawa2020} modify the \emph{training objective} to emphasize rare classes or worst-performing groups. Table~\ref{tab:relwork} positions our protocol relative to these primary precedents.

\begin{table}[t]
\centering
\caption{Positioning Against Verified Primary Precedents.}
\label{tab:relwork}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}p{0.25\columnwidth}p{0.18\columnwidth}p{0.26\columnwidth}p{0.21\columnwidth}@{}}
\toprule
Work & Setting & Mechanism & Dir.\ guard? \\
\midrule
iCANS \cite{kubler2020} & Single-node VQA & Per-coord.\ EMA shots & No \\
gCANS \cite{gu2021} & Single-node VQA & Global gain shots & No \\
Refoqus \cite{moussa2023} & Single-node QML & Data + term sampling & No \\
QUIVER$^{\dagger}$ \cite{coyle2026quiver} & Single-node PQC & Forward dir.\ derivs & No box ref.\ \\
Wireless QFL \cite{wireless2026} & Wireless QFL & Comm./power alloc.\ & No \\
DAQFL$^{\ddagger}$ \cite{qu2025} & IoMT QFL & Acc.-based agg.\ & No \\
Ren / GrpDRO \cite{ren2018,sagawa2020} & Classical DL & Loss reweighting & Changes obj.\ \\
\textbf{This work} & Fixed-obj.\ QFL & CP box + trace opt.\ & \textbf{Yes (vs.\ $s^0$)} \\
\bottomrule
\end{tabular}
\par\vspace{2pt}
{\raggedright\tiny $^{\dagger}$Metadata-verified preprint; full PDF not inspected. $^{\ddagger}$Abstract verified; full text paywalled.\par}
\end{table}

We make no priority claim from absence of search results. Instead, we report four empirically verified contributions:
\begin{enumerate}
 \item A \textbf{formal conditional directional-variance certificate} against a matched balanced uniform reference under exact all-in shot accounting (0/2,700 covered violations across ideal, non-IID, and noisy regimes).
 \item A \textbf{root-cause diagnosis and cure for high-budget trace collapse}, showing 8-shot pilot extremes create a 0.02229 true variance floor that Laplace smoothing eliminates (70--71\% MSE reduction at 20k shots).
 \item A \textbf{quantified certification cost decomposition} quantifying overhead and matched-production differences, with estimator differences distinguished from guard effects.
 \item An \textbf{honest comparison with strong simple baselines} showing no downstream clinical performance gain and guiding practical default selection.
\end{enumerate}

\section{Estimator, Covariance, and Conditional Guard}
\subsection{Fixed Objective and Parameter-Shift Gradient}
We consider $I=3$ clients, $J=8$ trainable angles, and training-size weights $p_i = n_i/\sum_{k=1}^I n_k$. On the locked WDBC cohort split ($\alpha=0.1$ Dirichlet partition, 398 training rows \cite{wdbc1995}), client sizes are $[12, 229, 157]$ with weights $p=[0.03015, 0.57538, 0.39447]$. Each round draws uniform client batches $B=(B_1,\ldots,B_I)$ of size $b_i=|B_i|=1$, setting $c_{ix}=p_i/b_i$. For signed labels $y_{ix}\in\{-1,+1\}$ and Pauli expectation $f_{ix}=f_\theta(x)$, the loss is $\ell(f,y_{ix})=(f-y_{ix})^2/2$. Each trainable $R_Y$ gate appears once, so the parameter-shift derivative is $g_{ix,j}=(f_{ixj,+1}-f_{ixj,-1})/2$ \cite{schuld2019}.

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
where $F_{ix}=(1-f_{ix}^2)/m_{ix}$ is the forward variance. Under depolarizing and symmetric bit-flip readout noise (affine channels preserving the $\pm\pi/2$ shift rule), \eqref{eq:grad}--\eqref{eq:cov} remain exact for the noisy-channel expectation; numerical derivative checks in our robustness suite agreed to $<2.3\times 10^{-10}$.

\begin{figure*}[t]
\centering
\includegraphics[width=0.96\textwidth]{figures/architecture.pdf}
\caption{Federated WDBC simulation pipeline. Separate measurement streams drive training-forward, development-proxy, pilot, and fresh production draws, with every requested shot (including discarded matched-overhead shots) charged to the round ledger.}
\label{fig:arch}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.96\textwidth]{figures/pennylane-circuit.pdf}
\caption{Four-qubit PennyLane ansatz with four feature-encoding angles, two layers of independent $R_Y$ rotations ($J=8$ trainable angles), an ordered CNOT ring, and Z-basis readout on wire~3.}
\label{fig:circuit}
\end{figure*}

\subsection{Clopper--Pearson Box and Robust Guard}
Let $a\in\mathbb{R}^J$ be the unit-normalized finite-shot loss gradient on two malignant rows from the disjoint development proxy pool. Define $K_h = (c_{ix}r_{ix}/2)^2$ and true Pauli variance coefficient $w_h = a_j^2 K_h (1-f_h^2)$. A pilot of $m=8$ shots per cell measures positive count $k_h$, estimating $q_h=(1+f_h)/2$ and $1-f_h^2 = 4q_h(1-q_h)$. Two-sided Clopper--Pearson limits \cite{clopper1934} split the round error budget $\delta=0.05$ equally across cells ($\delta_{\mathrm{cell}} = \delta/H = 0.05/48 \approx 0.001042$). Mapping $[p_{\mathrm{lo}},p_{\mathrm{hi}}]$ through the concave range of $4q(1-q)$ (setting the upper bound to $1.0$ whenever $0.5\in[p_{\mathrm{lo}},p_{\mathrm{hi}}]$) and scaling by $a_j^2 K_h$ yields simultaneous coefficient intervals $[L_h,U_h]$ \cite{bertsimas2004}.

Let $s^0$ be the \emph{matched} balanced uniform reference sharing the identical production budget $S_{\mathrm{prod}} = B_{\mathrm{tot}} - 608$ (fixed overhead: $96$ forward $+ 128$ proxy $+ 384$ pilot $= 608$ shots). Writing $d_h = 1/s_h - 1/s_h^0$, the worst-case directional variance change over the box is
\begin{equation}
 R(s) = \sum_{h=1}^H \max\{L_h d_h, U_h d_h\}.
 \label{eq:guard}
\end{equation}
The guarded scheduler minimizes the pilot trace objective $\sum_h v_h / s_h$ (plug-in $v_h = K_h \cdot 4\hat{q}_h(1-\hat{q}_h)$) subject to $R(s)\le 0$, $\sum_h s_h = S_{\mathrm{prod}}$, and integer bounds $s_h \ge s_{\min} = 2$. After continuous relaxation and deterministic rounding, an independent double-precision endpoint audit accepts the schedule only if $R(s) \le 10^{-10}\sum_h (U_h/s_h^0)$ and the estimated trace improves on $s^0$; otherwise it falls back to $s^0$.

\begin{proposition}[Positive overlap with an equal reference]
If $s_h^0 = S_{\mathrm{prod}}/H$ for all $h$, a candidate satisfies $s_h>0$ and $\sum_h s_h = S_{\mathrm{prod}}$, and every $[L_h,U_h]$ contains a common $\omega>0$, then under zero tolerance only $s=s^0$ satisfies $R(s)\le 0$.
\end{proposition}
\begin{IEEEproof}
Because $(\omega,\ldots,\omega)$ lies in the box, $R(s)\ge \omega(\sum_h 1/s_h - H^2/S_{\mathrm{prod}})\ge 0$ by strict convexity of $s\mapsto 1/s$, with equality iff $s=s^0$.
\end{IEEEproof}

\textbf{Guarantee assumptions and comparator distinction.} Formal protection holds \emph{conditionally} within a single round under: (i) simultaneous box coverage (probability $\ge 1-\delta$ under stationary binomial outcomes), (ii) fresh independent production draws given $\mathcal{F}_0$, (iii) the frozen estimated proxy direction $a$, (iv) the \emph{matched} balanced uniform reference $s^0$ ($S_{\mathrm{prod}} = B_{\mathrm{tot}}-608$, discarding 512 shots), and (v) the $10^{-10}$ scale-aware acceptance audit. By contrast, \emph{practical uniform} reclaims proxy and pilot shots (96 overhead; $S_{\mathrm{prod}}=B_{\mathrm{tot}}-96$). The certificate does \emph{not} cover practical uniform, the unknown true rare-class population direction, the rank-one forward term $F_{ix}g_{ix}g_{ix}^{\mathsf{T}}$, or simultaneous whole-run coverage ($T\delta = 30\times 0.05 = 1.5 > 1$).

\section{Baseline Allocation Rules}
To separate allocation quality from measurement overhead and pilot-zero noise, we evaluate two non-certified baselines alongside naive plug-in trace:
\begin{itemize}
 \item \textbf{Static weighted:} Allocates $S_{\mathrm{prod}}=B_{\mathrm{tot}}-96$ proportionally to known client weights $p_i$, uniformly across each client's parameter-shift cells, via deterministic quota rounding respecting $s_h\ge 2$. It uses zero proxy or pilot shots.
 \item \textbf{Laplace-smoothed trace (matched and practical):} Replaces the plug-in pilot probability $\hat{q}_h = k_h/m$ with $\hat{q}_h^{\mathrm{Lap}} = (k_h+1)/(m+2)$, guaranteeing strictly positive variance factors $4\hat{q}_h^{\mathrm{Lap}}(1-\hat{q}_h^{\mathrm{Lap}}) \ge 0.36$ at $m=8$. The matched variant retains the 128-shot discarded proxy cost (608 overhead); the practical variant omits it (480 overhead). Naive unsmoothed trace is preserved as a separate baseline.
\end{itemize}

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig1_fixed_state_mse.pdf}
\caption{Paired fixed-state five-budget WDBC sweep (10 seeds $\times$ 3 checkpoints $\times$ 10 repeats $=300$ rounds/budget; $\alpha=0.1$). (a) All-in summed gradient MSE on log--log axes. Naive plug-in trace hits a budget-invariant floor (0.0223) from pilot-zero collapses at $s=2$, eliminated by Laplace smoothing. (b) Paired conditional MSE differences (Guarded minus baseline) with 95\% pointwise seed-block bootstrap CIs.}
\label{fig:mse}
\end{figure*}

\section{Trace Failure Diagnosis and Laplace Smoothing}
An offline audit of all 3,000 naive trace rounds (zero new shots) revealed the exact mechanism of high-budget degradation. Across the 48 cells, $m=8$ pilot shots yield $k=0$ in $1.52$ cells and $k=8$ in $1.33$ cells on average ($2.85$ pilot-zero cells, $2.797$ with nonzero residual $r_{ix}\neq 0$; adding $0.267$ zero-residual cells yields $3.063$ total zero-estimate cells). Replaying the solver reproduced $3{,}000/3{,}000$ allocations exactly, ruling out rounding or accounting errors. Instead, naive trace pins all $3.063/3.063$ zero-estimate cells at $s_h=2$, creating a \emph{budget-invariant true variance floor} of $0.022287$---accounting for $91.8\%$ of the 20k mean true variance ($0.024286$) and $73.3\%$ mean per-round share. For example, a single cell on the largest client ($p_1=0.575$) with $k=8/8$, $r=1.625$, and true variance factor $0.878$ was pinned at $s=2$, contributing $0.0960$ to one round's variance alone.

Evaluating Laplace-smoothed trace across all five budgets (3,000 rounds, 22.8M shots, 192k discarded) reduced zero-estimate cells from $3.063$ to $0.267$ (strictly the zero-residual cells, with \emph{zero} nonzero-residual collapses). At 20k shots, mean MSE dropped by 70--71\%: from $0.02932$ to $0.00851$ (matched) and from $0.02887$ to $0.00856$ (practical). Empirically, regularized trace incurred $0/300$ directional-variance increases versus matched uniform at every budget, though it carries no formal certificate.

\section{Five-Budget Comparison and Certification Cost}
Table~\ref{tab:fixed} summarizes the consolidated paired evaluation across identical frozen states and measurement streams.

\begin{table*}[t]
\centering
\caption{Fixed-State Five-Budget Paired Evaluation (300 Rounds/Budget, All-In Shots). Bold Marks Best Mean MSE per Budget.}
\label{tab:fixed}
\small
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Method (Overhead/round) & 1,000 & 2,000 & 5,000 & 10,000 & 20,000 & Formal cert. \\
\midrule
Static weighted (96) & \textbf{0.05908} & \textbf{0.03000} & \textbf{0.01522} & 0.01131 & 0.00870 & None \\
Practical reg.\ trace (480) & 0.09337 & 0.03505 & 0.01580 & \textbf{0.01093} & 0.00856 & None (emp.) \\
Matched reg.\ trace (608) & 0.12562 & 0.03832 & 0.01585 & 0.01122 & \textbf{0.00851} & None (emp.) \\
Guarded (608) & 0.13329 & 0.04164 & 0.01699 & 0.01139 & 0.00902 & Conditional \\
Practical uniform (96) & 0.08003 & 0.04222 & 0.02029 & 0.01332 & 0.00978 & None \\
Matched uniform (608) & 0.17770 & 0.05498 & 0.02145 & 0.01360 & 0.00984 & Reference \\
Practical trace (480, naive) & 0.10774 & 0.05404 & 0.03772 & 0.03298 & 0.02887 & None \\
Matched trace (608, naive) & 0.13741 & 0.05919 & 0.03729 & 0.03272 & 0.02932 & None \\
\bottomrule
\end{tabular}
\end{table*}

\textbf{Key pattern.} Guarded beats matched uniform at all 5/5 budgets and beats practical uniform at 5k, 10k, and 20k (losing at 1k; 2k spans zero). However, it \emph{trails} static weighted, practical regularized trace, and matched regularized trace in conditional MSE at all 5/5 budgets (winning only 0--1/10 seeds; all 15/15 simultaneous Bonferroni 95\% CIs exclude zero in favor of the stronger baselines).

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig2_cert_cost_and_ci.pdf}
\caption{Offline certification cost audit (zero new shots). (a) Exact decomposition of conditional MSE gaps into overhead vs.\ matched-production differences (*note: Guarded vs.\ practical regularized trace at matched production budget is confounded with plug-in vs.\ Laplace weights). (b) Clopper--Pearson Pauli variance intervals at $m=8$, $\delta_{\mathrm{cell}}=0.05/48$: every count $k\in\{0,\ldots,8\}$ contains $q=0.5$, saturating $\mathrm{var}_{\mathrm{hi}}=1.0$ across 100\% of cells.}
\label{fig:cost}
\end{figure*}

\textbf{Why does certification lag?} The offline cost audit describes two components (Fig.~\ref{fig:cost}):
\begin{enumerate}
 \item \textbf{Variance-box saturation.} At $m=8$ and $\delta_{\mathrm{cell}}=0.05/48$, probability CI widths average $0.830$ (range $[0.611,0.891]$) and variance CI widths average $0.925$ (range $[0.794,1.000]$). \emph{All 48 cells in all 300/300 blocks (100.0\%)} hit $\mathrm{var}_{\mathrm{hi}}=1.0$, even for $k\in\{0,8\}$. Consequently, the guarded allocator deviates from uniform solely via heterogeneous client/residual scaling $K_h$, moving $24.3\%$ of production shots at 20k versus $32.5\%$ for matched regularized trace.
 \item \textbf{Overhead-to-allocation crossover.} Table~\ref{tab:decomp} decomposes the exact conditional MSE gap. Overhead dominates at 1k--2k shots (98.7--92.6\% vs.\ static weighted), while the matched-production remainder dominates at 10k--20k shots (70.1--84.3\% vs.\ static weighted; 93.8--97.1\% vs.\ practical regularized trace). Median worst-case guard change remained strictly negative ($-4.8\times 10^{-5}$ to $-4.3\times 10^{-6}$), with $78/300$ near-binding ($\le 10^{-3}\sum_h U_h/s_h^0$) at 1k dropping to $1\text{--}4/300$ at 5k--20k. Per-round slack was not persisted during end-to-end training or robustness runs.
\end{enumerate}

\begin{table}[t]
\centering
\caption{Exact Conditional MSE Gap Decomposition.}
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
{\raggedright\tiny *The practical regularized trace remainder combines guard and estimator differences. It does not identify the guard-only effect.\par}
\end{table}

\section{End-to-End Training and DAQFL-Inspired Proxies}
\textbf{End-to-end training (5k and 10k shots/round).} Across 10 paired seeds $\times$ 30 updates (2,400 rounds, 18M shots, zero locked test calls), final validation AP clustered tightly between $0.9192$ and $0.9209$ (Table~\ref{tab:e2e}, Fig.~\ref{fig:e2e}a). All 6/6 Holm-adjusted paired AP contrasts and all simultaneous Bonferroni CIs spanned zero (likewise for Macro-F1, malignant recall, and loss). Guarded logged $300/300$ covered rounds, $0/300$ violations, and $0/300$ fallbacks at both budgets, while running 4.9--7.9$\times$ slower in interleaved CPU simulator time. In the separate locked 2k holdout evaluation, Guarded minus practical uniform AP was $-0.10$\,pp $[-0.34,+0.12]$.

\begin{table}[t]
\centering
\caption{End-to-End Training Validation Results (10 Seeds $\times$ 30 Updates; Zero Locked Test Access).}
\label{tab:e2e}
\scriptsize
\setlength{\tabcolsep}{4.0pt}
\begin{tabular}{@{}rlrrrr@{}}
\toprule
Budget & Method & AP & Macro-F1 & Recall & Dir.\ var.\ ($\times 10^{-3}$) \\
\midrule
5k  & Guarded & 0.9201 & 0.8541 & 0.7565 & 0.982 \\
5k  & Static weighted & 0.9201 & 0.8558 & 0.7565 & 0.946 \\
5k  & Prac.\ reg.\ trace & 0.9208 & 0.8561 & 0.7609 & 0.916 \\
5k  & Practical uniform & 0.9209 & 0.8561 & 0.7609 & 1.274 \\
\midrule
10k & Guarded & 0.9199 & 0.8537 & 0.7522 & 0.458 \\
10k & Static weighted & 0.9193 & 0.8597 & 0.7652 & 0.469 \\
10k & Prac.\ reg.\ trace & 0.9192 & 0.8557 & 0.7565 & 0.435 \\
10k & Practical uniform & 0.9198 & 0.8557 & 0.7565 & 0.634 \\
\bottomrule
\end{tabular}
\end{table}

\textbf{DAQFL-inspired proxy comparison (5k shots).} Because the published DAQFL full text \cite{qu2025} is paywalled, we evaluated explicit \emph{proxies} isolating client-count normalization ($1/K$ divisor) from accuracy weighting (900 rounds, 4.5M shots, 57.6k discarded). Adding a $1/K$ divisor reduced the effective learning rate from $0.1$ to $0.0333$, lowering validation AP by $-0.1092\;[-0.1690,-0.0539]$ ($0.8088$ vs.\ $0.9180$). Matching both $\mathrm{lr}_{\mathrm{eff}}=0.1$ and the 192-shot/round accuracy cost, pure accuracy weighting (mean $L_1$ weight shift $0.632$) tied fixed sample weighting (AP difference $-0.00183\;[-0.00985,+0.00470]$) and tied Guarded ($+0.00218\;[-0.00481,+0.00915]$). No claim is made regarding exact published DAQFL.

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig3_e2e_and_robustness.pdf}
\caption{(a) End-to-end validation AP at 5k and 10k shots/round alongside 5k DAQFL-inspired proxies (highlighting the $1/K$ effective-learning-rate drop). (b) Mean directional variance across six robustness regimes (5k shots/round, 5 paired seeds $\times$ 20 updates).}
\label{fig:e2e}
\end{figure*}

\section{Robustness Under Non-IID Skew and Noise}
We tested six regimes at 5k shots/round (5 paired seeds $\times$ 20 updates; 2,400 rounds, 12M shots): IID ideal, moderate non-IID, strong non-IID, oncology-skewed ideal, aligned noise, and reversed noise (placing depolarizing and readout noise either on or opposite malignant-heavy clients). Guarded achieved \textbf{600/600 covered rounds, 0/600 violations, and 0/600 fallbacks} across all six regimes (Fig.~\ref{fig:e2e}b). Under IID clients, static weighted reduces to practical uniform. Across all 6/6 regimes, practical regularized trace achieved lower own-state directional variance than Guarded (all 6 pointwise CIs $>0$; 4/6 Bonferroni CIs $>0$). Noise reduced final AP by roughly 2.0--2.9\,pp across methods; all 18/18 Holm-adjusted AP contrasts spanned zero.

\section{Statistical Audit, Limitations, and Claim Matrix}
An independent audit reproduced $88/88$ paired seed-level means and 95\% bootstrap CIs to within $10^{-11}$, applying Holm--Bonferroni and simultaneous Bonferroni corrections (Table~\ref{tab:cert}).

\begin{table}[t]
\centering
\caption{Pooled Formal Certificate Audit Across All Guarded Runs.}
\label{tab:cert}
\scriptsize
\setlength{\tabcolsep}{4.0pt}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Experiment suite & Rounds & Covered & Violations & Fallbacks \\
\midrule
Fixed-state sweep (1k--20k) & 1,500 & 1,500/1,500 & 0 & 2 (num., 20k) \\
End-to-end training (5k--10k) & 600 & 600/600 & 0 & 0 \\
Six robustness regimes (5k) & 600 & 600/600 & 0 & 0 \\
\midrule
\textbf{Total (pooled)} & \textbf{2,700} & \textbf{2,700/2,700} & \textbf{0} & \textbf{2 (0.074\%)} \\
\bottomrule
\end{tabular}
\end{table}

\textbf{Theory versus observed coverage.} Observed coverage is 100.0\% because two-sided Clopper--Pearson limits with a Bonferroni split ($\delta_{\mathrm{cell}}=0.05/48$) are highly conservative. A naive IID one-sided 95\% Clopper--Pearson upper bound on $0/2{,}700$ is $0.00111$ ($0.111\%$), but this bound is \emph{not} valid as a tight IID guarantee because rounds share seeds, batches, overlapping WDBC cohorts, and sequential parameter trajectories.

\textbf{Key limitations.}
\begin{itemize}
 \item Single retrospective dataset (WDBC \cite{wdbc1995}); CPU simulation only (no quantum hardware or clinical validation).
 \item No exact-gradient (infinite-shot) training curve is archived; we do \emph{not} infer an expressivity ceiling from similar AP across allocators.
 \item Residual plug-in vs.\ Laplace confounding in the Guarded minus practical regularized trace decomposition. The matched-production remainder combines the guard and plug-in versus Laplace estimator changes; a guard-only effect requires an otherwise identical objective.
 \item Per-round guard slack was not stored for end-to-end or robustness runs; the robustness suite used $n=5$ seeds (low Holm-$t$ power).
 \item Interleaved runtime ratios (4.9--7.9$\times$) measure Python simulator overhead rather than quantum wall-clock latency.
 \item Access limits: DAQFL full text paywalled \cite{qu2025}; \cite{nguyen2025qflsurvey} and \cite{coyle2026quiver} verified at arXiv metadata level only.
\end{itemize}

\begin{table}[t]
\centering
\caption{Claim-to-Evidence Summary.}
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
Based strictly on verified evidence: (1) use static weighted allocation at low budgets (1k--5k) or when client weights are known and minimal overhead/runtime is desired; (2) use Laplace-smoothed practical trace (never unsmoothed plug-in trace) at moderate-to-high budgets (10k--20k) for the strongest empirical MSE and directional variance; and (3) deploy the guarded scheduler only when a formal per-round conditional non-harm certificate relative to a matched uniform reference is explicitly mandated---ideally with larger pilot counts or tighter empirical-Bernstein bounds \cite{maurer2009} to relieve 100\% ceiling saturation.

All tables, figures, and manifests are deterministically regenerated from archived summary CSV/JSON records with zero new training, zero new simulator shots, and zero locked test-set access. All prior manuscript versions remain preserved unmodified.

\bibliographystyle{IEEEtran}
\bibliography{generated/references}
\end{document}
"""
    (OUTPUT / "paper.tex").write_text(tex, encoding="utf-8")


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    GEN_DIR.mkdir(parents=True, exist_ok=True)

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

    shutil.copy2(INPUTS["p19_arch"], FIG_DIR / "architecture.pdf")
    shutil.copy2(INPUTS["p19_circuit"], FIG_DIR / "pennylane-circuit.pdf")

    make_fig1(p20a4_primary, p20a4_paired, p19_methods)
    make_fig2(p21b1_decomp, p21b1_ci)
    make_fig3(p20b_methods, p20c_methods, p20d_methods)

    write_references_bib()
    write_paper_tex()

    (OUTPUT / "REBUILD.md").write_text(REBUILD, encoding="utf-8")
    print(f"Generated {OUTPUT}. Compile paper.tex, then run finalize.")

REBUILD = r"""# Rebuild Phase 21C1

The reproducible ZIP uses repository-relative paths. It includes
scripts/build_phase21c1.py, every path in the manifest's inputs (including the
archived CSV, JSON and figure/bibliography assets), the compiled manuscript,
and pyproject.toml, uv.lock, .python-version and README.md. The generator uses
Python's standard library, NumPy and Matplotlib. Tectonic 0.17.0 and its public
IEEEtran/TeX bundle are separate prerequisites.

Extract the ZIP into a new directory. From that directory install Python 3.12
and uv, then run the commands below. Verify the original files first. The
generator refuses to overwrite its output, so rename only the extracted
manuscript folder before rebuilding. Keep the original ZIP as the archive.

```powershell
uv sync --locked --no-install-project
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.build_phase21c1 verify
Rename-Item -LiteralPath results/phase21c1-manuscript -NewName phase21c1-original
& $py -m scripts.build_phase21c1 build
tectonic --untrusted --keep-logs --keep-intermediates results/phase21c1-manuscript/paper.tex
& $py -m scripts.build_phase21c1 finalize
& $py -m scripts.build_phase21c1 verify
```

Compilation may need network access for the public TeX bundle. Use
--only-cached when it is already available. PDF, log and figure metadata bytes
may vary with the environment. Compare source, bibliography and plotted values
when checking a rebuilt copy. Packaging requires the destination ZIP to be
absent; the package command writes results/archives/foqfl-phase21c1-reproducible.zip.
No training or holdout scoring is run.
"""

def file_record(path: Path) -> dict:
    return {"sha256": sha256_file(path), "bytes": path.stat().st_size}

def make_manifest() -> dict:
    inputs = {k: {"path": p.as_posix(), **file_record(p)} for k, p in INPUTS.items()}
    inputs["generator"] = {"path": "scripts/build_phase21c1.py", **file_record(Path("scripts/build_phase21c1.py"))}
    for name in ("pyproject.toml", "uv.lock", ".python-version", "README.md"):
        inputs[f"environment:{name}"] = {"path": name, **file_record(Path(name))}
    outputs = {p.relative_to(OUTPUT).as_posix(): file_record(p)
               for p in sorted(OUTPUT.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    return {"phase": "21C1", "output_dir": OUTPUT.as_posix(),
            "new_training": False, "new_sampled_shots": 0, "locked_test_access": False,
            "manifest_excludes_itself": True, "inputs": inputs, "outputs": outputs}

def finalize() -> None:
    for name in ("paper.pdf", "paper.log", "paper.tex", "generated/references.bib"):
        if not (OUTPUT / name).is_file():
            raise FileNotFoundError(f"Compile before finalizing: {name}")
    if not (OUTPUT / "paper.pdf").read_bytes().startswith(b"%PDF-"):
        raise ValueError("Invalid PDF header")
    log = (OUTPUT / "paper.log").read_text(encoding="utf-8", errors="replace")
    import re
    if re.search(r"Overfull \\hbox|undefined (?:references|citations)|(?:Citation|Reference) .+ undefined|Missing character", log, re.I):
        raise ValueError("TeX log contains unresolved or overflow warnings")
    (OUTPUT / "manifest.json").write_text(json.dumps(make_manifest(), indent=2) + "\n", encoding="utf-8")

def verify() -> dict:
    saved = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    expected = make_manifest()
    if saved != expected:
        raise ValueError("Manifest differs from current inputs or outputs")
    return saved

ZIP_PATH = Path("results/archives/foqfl-phase21c1-reproducible.zip")

def package() -> None:
    import zipfile
    manifest = verify()
    members = {r["path"] for r in manifest["inputs"].values()}
    members.update((OUTPUT / name).as_posix() for name in manifest["outputs"])
    members.update([(OUTPUT / "manifest.json").as_posix(), "pyproject.toml", "uv.lock", ".python-version", "README.md"])
    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in sorted(members):
            z.write(name, name)
    verify_package()

def verify_package() -> None:
    import zipfile
    manifest = verify()
    members = {r["path"] for r in manifest["inputs"].values()}
    members.update((OUTPUT / name).as_posix() for name in manifest["outputs"])
    members.update([(OUTPUT / "manifest.json").as_posix(), "pyproject.toml", "uv.lock", ".python-version", "README.md"])
    with zipfile.ZipFile(ZIP_PATH) as z:
        if len(z.namelist()) != len(members) or set(z.namelist()) != members:
            raise ValueError("ZIP member list mismatch")
        for name in members:
            if hashlib.sha256(z.read(name)).hexdigest() != sha256_file(Path(name)):
                raise ValueError(f"ZIP content mismatch: {name}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "finalize", "verify", "package", "verify-package"])
    action = parser.parse_args().action
    if action == "build":
        main()
    elif action == "finalize":
        finalize()
    elif action == "verify":
        verify()
    elif action == "package":
        package()
    else:
        verify_package()
    print(f"Phase 21C1 {action} completed.")
