"""Phase 20E statistical, multiple-comparison, and certificate audit (0 new shots).

Reuses verified outputs from Phases 19, 20A1-20A4, 20B, 20C, and 20D only.
Does not access the locked test set or modify any prior results or manuscripts.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel, wilcoxon

from .build_manuscript import check, digest, encoded, file_bytes, read
from .phase19_analysis import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED

OUTPUT = Path("results/phase20e-stats-audit")
P19_DIR = Path("results/phase19-sweep")
P20A2_DIR = Path("results/phase20a2-static-weighted")
P20A3_DIR = Path("results/phase20a3-regularized-trace")
P20A4_DIR = Path("results/phase20a4-paired-eval")
P20B_DIR = Path("results/phase20b-training")
P20C_DIR = Path("results/phase20c-daqfl")
P20D_DIR = Path("results/phase20d-robustness")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted


def _paired_stats(diff: np.ndarray, draws: np.ndarray, n_family: int) -> dict:
    diff = np.asarray(diff, dtype=float)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    dz = (mean / sd) if sd > 0 else (0.0 if mean == 0 else float(np.sign(mean) * np.inf))
    boot_means = diff[draws].mean(axis=1)
    pt_lo, pt_hi = np.quantile(boot_means, [0.025, 0.975])
    alpha_bonf = 0.05 / n_family
    sim_lo, sim_hi = np.quantile(boot_means, [alpha_bonf / 2.0, 1.0 - alpha_bonf / 2.0])
    if sd == 0:
        t_p = 1.0 if mean == 0 else 0.0
    else:
        t_p = float(ttest_rel(diff, np.zeros_like(diff)).pvalue)
    try:
        w_p = 1.0 if np.all(diff == 0) else float(wilcoxon(diff, zero_method="wilcox").pvalue)
    except ValueError:
        w_p = 1.0
    return {
        "n_seeds": len(diff),
        "mean_diff": mean,
        "sd_diff": sd,
        "cohens_dz": dz,
        "pt_ci_low": float(pt_lo),
        "pt_ci_high": float(pt_hi),
        "bonf_ci_low": float(sim_lo),
        "bonf_ci_high": float(sim_hi),
        "paired_t_p": t_p,
        "wilcoxon_p": w_p,
    }


def _verify_ci_match(recomputed: dict, saved_row: dict, prefix: str, tol: float = 1e-11) -> None:
    check(abs(recomputed["mean_diff"] - float(saved_row[f"{prefix}_mean"])) < tol,
          f"mean mismatch for {prefix}")
    check(abs(recomputed["pt_ci_low"] - float(saved_row[f"{prefix}_low"])) < tol,
          f"low CI mismatch for {prefix}")
    check(abs(recomputed["pt_ci_high"] - float(saved_row[f"{prefix}_high"])) < tol,
          f"high CI mismatch for {prefix}")


def run_audit(output: Path = OUTPUT) -> dict:
    # 1. Reconstruct seed-level arrays for Phase 20A4 verification & multiplicity.
    p19_manifest = read(P19_DIR / "manifest.json")
    p19_rows = read(P19_DIR / "verified.json")["rows"]
    p20a2_rows = json.loads(gzip.decompress(file_bytes(P20A2_DIR / "records.json.gz")))
    p20a3_rows = json.loads(gzip.decompress(file_bytes(P20A3_DIR / "records.json.gz")))
    all_fixed = p19_rows + p20a2_rows + p20a3_rows
    seeds_10 = list(p19_manifest["fixed_config"]["seeds"])
    budgets_5 = list(p19_manifest["budgets"])
    draws_10_a4 = np.random.default_rng(BOOTSTRAP_SEED).integers(len(seeds_10), size=(BOOTSTRAP_REPLICATES, len(seeds_10)))

    saved_a4_paired = {
        (int(r["budget"]), r["contrast"]): r for r in _read_csv(P20A4_DIR / "paired-contrasts.csv")
    }
    a4_baselines = ("static_weighted", "practical_regularized_trace", "regularized_trace_reference", "practical_uniform")
    family_rows = []
    verified_checks = 0

    for metric_col, fam_name in (("mse", "20A4_fixed_state_mse"), ("conditional_mse", "20A4_fixed_state_cond_mse")):
        raw_items = []
        for b in budgets_5:
            b_rows = [r for r in all_fixed if int(r["budget"]) == b]
            seed_means = {}
            for m in ("guarded_box", *a4_baselines):
                seed_means[m] = np.array([
                    np.mean([r[metric_col] for r in b_rows if r["method"] == m and int(r["seed"]) == s])
                    for s in seeds_10
                ])
            for base in a4_baselines:
                diff = seed_means["guarded_box"] - seed_means[base]
                st = _paired_stats(diff, draws_10_a4, n_family=len(budgets_5) * len(a4_baselines))
                _verify_ci_match(st, saved_a4_paired[(b, f"guarded_box_minus_{base}")], metric_col)
                verified_checks += 1
                raw_items.append({
                    "family": fam_name,
                    "scope": f"budget_{b}",
                    "contrast": f"guarded_box_minus_{base}",
                    "metric": metric_col,
                    **st,
                })
        adj_t = _holm_bonferroni([r["paired_t_p"] for r in raw_items])
        adj_w = _holm_bonferroni([r["wilcoxon_p"] for r in raw_items])
        for r, pt, pw in zip(raw_items, adj_t, adj_w, strict=True):
            r["holm_t_p"] = pt
            r["holm_wilcoxon_p"] = pw
            r["holm_t_sig_05"] = pt < 0.05
            r["bonf_ci_excludes_0"] = (r["bonf_ci_low"] > 0) or (r["bonf_ci_high"] < 0)
            family_rows.append(r)

    # 2. Verify Phase 20B end-to-end training paired stats & multiplicity.
    p20b_seeds = _read_csv(P20B_DIR / "seed-results.csv")
    saved_20b_paired = {(int(r["budget"]), r["contrast"]): r for r in _read_csv(P20B_DIR / "paired.csv")}
    draws_10_b = np.random.default_rng(20020).integers(10, size=(20_000, 10))
    b_bases = ("static_weighted", "practical_regularized_trace", "practical_uniform")
    for metric_col, fam_name in (("final_ap", "20B_e2e_val_ap"), ("mean_dir_var", "20B_e2e_dir_var")):
        raw_items = []
        for b in (5000, 10000):
            for base in b_bases:
                g_vals = np.array([float(r[metric_col]) for r in sorted(
                    [x for x in p20b_seeds if int(x["budget"]) == b and x["method"] == "guarded_box"],
                    key=lambda x: int(x["seed"])
                )])
                b_vals = np.array([float(r[metric_col]) for r in sorted(
                    [x for x in p20b_seeds if int(x["budget"]) == b and x["method"] == base],
                    key=lambda x: int(x["seed"])
                )])
                st = _paired_stats(g_vals - b_vals, draws_10_b, n_family=2 * len(b_bases))
                _verify_ci_match(st, saved_20b_paired[(b, f"guarded_box_minus_{base}")], metric_col)
                verified_checks += 1
                raw_items.append({
                    "family": fam_name,
                    "scope": f"budget_{b}",
                    "contrast": f"guarded_box_minus_{base}",
                    "metric": metric_col,
                    **st,
                })
        adj_t = _holm_bonferroni([r["paired_t_p"] for r in raw_items])
        adj_w = _holm_bonferroni([r["wilcoxon_p"] for r in raw_items])
        for r, pt, pw in zip(raw_items, adj_t, adj_w, strict=True):
            r["holm_t_p"] = pt
            r["holm_wilcoxon_p"] = pw
            r["holm_t_sig_05"] = pt < 0.05
            r["bonf_ci_excludes_0"] = (r["bonf_ci_low"] > 0) or (r["bonf_ci_high"] < 0)
            family_rows.append(r)

    # 3. Verify Phase 20D robustness paired stats & multiplicity.
    p20d_seeds = _read_csv(P20D_DIR / "seed-results.csv")
    saved_20d_paired = {(r["condition"], r["contrast"]): r for r in _read_csv(P20D_DIR / "paired.csv")}
    conds_d = list(dict.fromkeys(r["condition"] for r in p20d_seeds))
    draws_5_d = np.random.default_rng(20022).integers(5, size=(20_000, 5))
    for metric_col, fam_name in (("final_ap", "20D_robust_val_ap"), ("mean_dir_var", "20D_robust_dir_var")):
        raw_items = []
        for cond in conds_d:
            for base in b_bases:
                g_vals = np.array([float(r[metric_col]) for r in sorted(
                    [x for x in p20d_seeds if x["condition"] == cond and x["method"] == "guarded_box"],
                    key=lambda x: int(x["seed"])
                )])
                b_vals = np.array([float(r[metric_col]) for r in sorted(
                    [x for x in p20d_seeds if x["condition"] == cond and x["method"] == base],
                    key=lambda x: int(x["seed"])
                )])
                st = _paired_stats(g_vals - b_vals, draws_5_d, n_family=len(conds_d) * len(b_bases))
                _verify_ci_match(st, saved_20d_paired[(cond, f"guarded_box_minus_{base}")], metric_col)
                verified_checks += 1
                raw_items.append({
                    "family": fam_name,
                    "scope": cond,
                    "contrast": f"guarded_box_minus_{base}",
                    "metric": metric_col,
                    **st,
                })
        adj_t = _holm_bonferroni([r["paired_t_p"] for r in raw_items])
        adj_w = _holm_bonferroni([r["wilcoxon_p"] for r in raw_items])
        for r, pt, pw in zip(raw_items, adj_t, adj_w, strict=True):
            r["holm_t_p"] = pt
            r["holm_wilcoxon_p"] = pw
            r["holm_t_sig_05"] = pt < 0.05
            r["bonf_ci_excludes_0"] = (r["bonf_ci_low"] > 0) or (r["bonf_ci_high"] < 0)
            family_rows.append(r)

    # 4. Certificate & coverage audit across Phases 19, 20B, 20D.
    p19_prot = [r for r in _read_csv(P20A4_DIR / "protection-and-guarantees.csv") if r["method"] == "guarded_box"]
    p20b_g = [r for r in _read_csv(P20B_DIR / "methods.csv") if r["method"] == "guarded_box"]
    p20d_g = [r for r in _read_csv(P20D_DIR / "methods.csv") if r["method"] == "guarded_box"]

    cert_rows = [
        {
            "phase": "19_fixed_state",
            "rounds": sum(int(r["fallback_eligible"]) for r in p19_prot),
            "covered_events": sum(int(r["covered_family_events"]) for r in p19_prot),
            "covered_eligible": sum(int(r["covered_family_eligible"]) for r in p19_prot),
            "cert_violations": sum(int(r["covered_cert_violations_events"]) for r in p19_prot),
            "fallbacks": sum(int(r["fallback_events"]) for r in p19_prot),
            "inc_vs_matched_uniform": sum(int(r["inc_vs_matched_uniform_events"]) for r in p19_prot),
            "inc_vs_practical_uniform": sum(int(r["inc_vs_practical_uniform_events"]) for r in p19_prot),
        },
        {
            "phase": "20B_e2e_training",
            "rounds": sum(int(r["seeds"]) * int(r["rounds_per_seed"]) for r in p20b_g),
            "covered_events": sum(int(r["covered_events"]) for r in p20b_g),
            "covered_eligible": sum(int(r["covered_eligible"]) for r in p20b_g),
            "cert_violations": sum(int(r["cert_violations"]) for r in p20b_g),
            "fallbacks": sum(int(r["fallbacks"]) for r in p20b_g),
            "inc_vs_matched_uniform": "",
            "inc_vs_practical_uniform": "",
        },
        {
            "phase": "20D_robustness",
            "rounds": sum(int(r["seeds"]) * 20 for r in p20d_g),
            "covered_events": sum(int(r["covered_events"]) for r in p20d_g),
            "covered_eligible": sum(int(r["covered_eligible"]) for r in p20d_g),
            "cert_violations": sum(int(r["cert_violations"]) for r in p20d_g),
            "fallbacks": sum(int(r["fallbacks"]) for r in p20d_g),
            "inc_vs_matched_uniform": "",
            "inc_vs_practical_uniform": "",
        },
    ]
    total_rounds = sum(r["rounds"] for r in cert_rows)
    total_covered = sum(r["covered_events"] for r in cert_rows)
    total_viol = sum(r["cert_violations"] for r in cert_rows)
    total_fb = sum(r["fallbacks"] for r in cert_rows)
    cp_upper_95 = 1.0 - (0.05 ** (1.0 / total_rounds)) if total_viol == 0 else None

    cert_summary = {
        "total_guarded_rounds_audited": total_rounds,
        "total_covered_families": total_covered,
        "coverage_rate": total_covered / total_rounds,
        "total_covered_violations": total_viol,
        "total_fallbacks": total_fb,
        "fallback_rate": total_fb / total_rounds,
        "nominal_round_delta": 0.05,
        "nominal_cell_delta": 0.05 / 48.0,
        "naive_iid_cp_95_upper_bound_on_violation_rate": cp_upper_95,
        "non_independence_caveat": (
            "The 2,700 rounds are NOT IID: they share seeds, batches, overlapping WDBC cohorts, "
            "and sequential parameter trajectories. Treat 0/2,700 as empirical verification rather "
            "than a tight IID binomial bound."
        ),
        "theoretical_vs_empirical": {
            "guaranteed_by_proposition": (
                "Conditional on simultaneous box coverage of all 48 Pauli variance coefficients, "
                "fresh independent production draws, the frozen estimated proxy direction a_hat, and "
                "the exact matched balanced uniform reference schedule (production = budget - 608)."
            ),
            "not_guaranteed": [
                "Protection of the true rare-class population direction",
                "Protection relative to practical_uniform (512 extra production shots)",
                "Simultaneous whole-run coverage over T=30 rounds (naive union bound T*0.05 = 1.5 > 1)",
                "Superior gradient MSE vs. static_weighted or regularized trace",
                "Improved downstream classification AP, Macro-F1, or malignant recall",
            ],
        },
    }

    # 5. Claim-to-Evidence matrix.
    claims = [
        {
            "claim": "Guarded beats matched uniform in fixed-state gradient MSE across 1k-20k shots",
            "status": "SUPPORTED",
            "evidence": "Phase 19 & 20A4: 5/5 pointwise CIs < 0; Holm-adjusted t-p check in multiplicity-audit.csv",
        },
        {
            "claim": "Guarded beats practical uniform in fixed-state gradient MSE at 5k-20k shots",
            "status": "SUPPORTED",
            "evidence": "Phase 19 & 20A4: wins at 5k, 10k, 20k; loses at 1k; 2k spans zero",
        },
        {
            "claim": "Guarded beats strongest simple baselines (static_weighted, regularized trace) in MSE",
            "status": "UNSUPPORTED",
            "evidence": "Phase 20A2-20A4: loses in cond. MSE at all 5/5 budgets (0-1/10 seed wins)",
        },
        {
            "claim": "Naive trace degradation at high budgets is caused by pilot-zero collapse at s=2",
            "status": "SUPPORTED",
            "evidence": "Phase 20A1 (0.02229 budget-invariant floor) & 20A3 (Laplace cuts 20k MSE by 70-71%)",
        },
        {
            "claim": "Guarded preserves conditional directional variance vs. matched uniform",
            "status": "SUPPORTED",
            "evidence": "2,700/2,700 covered, 0/2,700 violations, 2/2,700 numerical fallbacks (19, 20B, 20D)",
        },
        {
            "claim": "Guarded improves end-to-end classification AP, Macro-F1, or malignant recall",
            "status": "UNSUPPORTED",
            "evidence": "Phase 20B (5k, 10k): all paired AP/F1/recall/loss CIs span zero; locked 2k AP -0.10 pp [-0.34, +0.12]",
        },
        {
            "claim": "Guarded outperforms DAQFL exactly as published",
            "status": "UNSUPPORTED",
            "evidence": "Phase 20C: DAQFL full text paywalled; lr_eff-matched proxy tied with Guarded (AP diff +0.0022 [-0.0048, +0.0092])",
        },
        {
            "claim": "Certificate holds empirically under non-IID skew and heterogeneous depolarizing/readout noise",
            "status": "SUPPORTED",
            "evidence": "Phase 20D: 600/600 covered, 0/600 violations, 0/600 fallbacks across 6 conditions",
        },
        {
            "claim": "Evidence generalizes beyond WDBC or to quantum hardware",
            "status": "NEEDS_FURTHER_EVIDENCE",
            "evidence": "All results are retrospective CPU simulations on WDBC (Phase 14 CTG used synthetic fallback)",
        },
    ]

    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "multiplicity-audit.csv", family_rows)
    _write_csv(output / "certificate-audit.csv", cert_rows)
    _write_csv(output / "claim-to-evidence.csv", claims)

    manifest = {
        "phase": "20E",
        "title": "Statistical, multiple-comparison, and certificate audit",
        "new_sampled_shots": 0,
        "test_scoring_calls": 0,
        "verified_ci_recomputations": verified_checks,
        "max_ci_tolerance": 1e-11,
    }
    summary = {
        "manifest": manifest,
        "certificate_summary": cert_summary,
        "claims": claims,
    }
    (output / "manifest.json").write_bytes(encoded(manifest))
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compact console summary.
    sig_counts = {}
    for fam in dict.fromkeys(r["family"] for r in family_rows):
        sub = [r for r in family_rows if r["family"] == fam]
        sig_counts[fam] = {
            "contrasts": len(sub),
            "holm_t_sig_05": sum(bool(r["holm_t_sig_05"]) for r in sub),
            "bonf_ci_excludes_0": sum(bool(r["bonf_ci_excludes_0"]) for r in sub),
        }
    print(json.dumps({
        "verified_ci_recomputations": verified_checks,
        "certificate_totals": {
            "rounds": total_rounds,
            "covered": total_covered,
            "violations": total_viol,
            "fallbacks": total_fb,
            "naive_iid_cp_95_upper_bound": round(cp_upper_95, 6),
        },
        "family_significance": sig_counts,
        "new_sampled_shots": 0,
        "output": output.as_posix(),
    }, indent=2))
    return summary


if __name__ == "__main__":
    run_audit()
