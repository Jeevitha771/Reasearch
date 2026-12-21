"""Phase 21B1 certification cost audit (0 new sampled shots, 0 test calls).

Uses existing Phase 19 compressed ledgers and Phase 20A2-20E summaries only.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from foqfl.config import BaselineMethod, Method
from foqfl.gradients import SharedResidual, ShiftSamples
from foqfl.intervals import IntervalMethod, pauli_variance_interval, probability_interval
from foqfl.protection import direction_from_samples, summarize_pilots
from foqfl.sampling import ShotEstimate, Stage

from .build_manuscript import check, digest, encoded, file_bytes, read
from .phase19_sweep import (
    BUDGETS,
    GUARD,
    OUTPUT as P19_DIR,
    _records,
    chunk_path,
    frozen_inputs,
    read_chunk,
    recorded_shots,
)

OUTPUT = Path("results/phase21b1-cert-cost-audit")
P20A2_DIR = Path("results/phase20a2-static-weighted")
P20A3_DIR = Path("results/phase20a3-regularized-trace")
P20A4_DIR = Path("results/phase20a4-paired-eval")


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


def run_audit(output: Path = OUTPUT) -> dict:
    manifest, configs, _, _ = frozen_inputs()
    config0 = configs[BUDGETS[0]]
    shape = (config0.clients * config0.batch_size, config0.angles, 2)
    client = np.repeat(np.arange(config0.clients), config0.batch_size)
    n_cells = int(np.prod(shape))
    m_pilot = config0.pilot_shots_per_sign
    cell_delta = 0.05 / n_cells

    # 1. Exact Clopper-Pearson lookup table for m=8, delta_cell = 0.05/48.
    cp_lookup = []
    for k in range(m_pilot + 1):
        pi = probability_interval(np.array([k]), np.array([m_pilot]), cell_delta,
                                  method=IntervalMethod.CLOPPER_PEARSON)
        vi = pauli_variance_interval(pi)
        cp_lookup.append({
            "k": k,
            "m": m_pilot,
            "q_hat": k / m_pilot,
            "p_lo": float(pi.lower[0]),
            "p_hi": float(pi.upper[0]),
            "p_width": float(pi.width[0]),
            "var_pt": float(4.0 * (k / m_pilot) * (1.0 - k / m_pilot)),
            "var_lo": float(vi.lower[0]),
            "var_hi": float(vi.upper[0]),
            "var_width": float(vi.width[0]),
            "hits_ceiling_1": bool(vi.upper[0] == 1.0),
        })

    # 2. Overhead quantification table.
    a4_methods = {(int(r["budget"]), r["method"]): r for r in _read_csv(P20A4_DIR / "primary-methods.csv")}
    overhead_rows = []
    for b in BUDGETS:
        g_prod = b - 608
        rt_prod = b - 480
        sw_prod = b - 96
        g_rt = float(a4_methods[(b, GUARD.value)]["runtime_ms_mean"])
        rt_rt = float(a4_methods[(b, BaselineMethod.PRACTICAL_REGULARIZED_TRACE.value)]["runtime_ms_mean"])
        sw_rt = float(a4_methods[(b, BaselineMethod.STATIC_WEIGHTED.value)]["runtime_ms_mean"])
        overhead_rows.append({
            "budget": b,
            "guarded_overhead": 608,
            "guarded_production": g_prod,
            "prac_reg_trace_overhead": 480,
            "prac_reg_trace_production": rt_prod,
            "extra_vs_prac_reg_trace_shots": 128,
            "extra_vs_prac_reg_trace_pct_total": 100.0 * 128.0 / b,
            "extra_vs_prac_reg_trace_pct_prod_loss": 100.0 * 128.0 / rt_prod,
            "static_weighted_overhead": 96,
            "static_weighted_production": sw_prod,
            "extra_vs_static_weighted_shots": 512,
            "extra_vs_static_weighted_pct_total": 100.0 * 512.0 / b,
            "extra_vs_static_weighted_pct_prod_loss": 100.0 * 512.0 / sw_prod,
            "guarded_runtime_ms": g_rt,
            "prac_reg_trace_runtime_ms": rt_rt,
            "static_weighted_runtime_ms": sw_rt,
            "runtime_ratio_vs_prac_reg_trace": g_rt / rt_rt,
            "runtime_ratio_vs_static_weighted": g_rt / sw_rt,
        })

    # 3. Constraint binding / slack & CI widths from all 1,500 Phase 19 Guarded rounds.
    by_budget_status = defaultdict(Counter)
    by_budget_slack = defaultdict(list)
    by_budget_wc = defaultdict(list)
    by_budget_tol = defaultdict(list)
    by_budget_moved = defaultdict(list)
    all_p_widths, all_v_widths = [], []
    all_var_hi_eq_1 = []
    rounds_all_cells_hi_1 = 0
    rounds_total = 0

    for anchor in manifest["anchors"]:
        doc = read_chunk(chunk_path(P19_DIR, anchor))
        exact = doc["exact"]
        labels = np.asarray(exact["labels"], dtype=float)
        for rec in doc["records"]:
            row = rec["round"]
            if row["method"] != GUARD.value:
                continue
            b = int(rec["budget"])
            alloc = row["allocation"]
            status = alloc["status"]
            by_budget_status[b][status] += 1
            guard = alloc["guard"]
            wc = guard["worst_change"]
            tol = guard["tolerance"]
            if wc is not None and tol is not None:
                by_budget_wc[b].append(float(wc))
                by_budget_tol[b].append(float(tol))
                by_budget_slack[b].append(float(tol - wc))
            shots = np.asarray(alloc["shots"], dtype=float)
            ref = np.asarray(alloc["reference"], dtype=float)
            by_budget_moved[b].append(float(np.sum(np.abs(shots - ref)) / 2.0))

            # Recompute pilot CI widths once per (anchor, repeat) using budget==1000 only to avoid 5x duplication.
            if b == BUDGETS[0]:
                ledger = _records(rec["ledger"])
                fwd = recorded_shots(ledger, Stage.TRAIN_FORWARD, labels.shape)
                residual = SharedResidual(fwd, labels)
                pilots = ShiftSamples(recorded_shots(ledger, Stage.PILOT, shape), Stage.PILOT)
                summary = summarize_pilots(residual, pilots, client, anchor["weights"], None)
                pw = summary.probability_upper - summary.probability_lower
                vw = summary.variance_upper - summary.variance_lower
                all_p_widths.extend(pw.tolist())
                all_v_widths.extend(vw.tolist())
                hits_1 = summary.variance_upper == 1.0
                all_var_hi_eq_1.extend(hits_1.tolist())
                if bool(np.all(hits_1)):
                    rounds_all_cells_hi_1 += 1
                rounds_total += 1

    # Also measure shots moved by regularized_trace_reference and static_weighted at identical budget.
    p20a2_recs = json.loads(gzip.decompress(file_bytes(P20A2_DIR / "records.json.gz")))
    p20a3_recs = json.loads(gzip.decompress(file_bytes(P20A3_DIR / "records.json.gz")))
    reg_moved = defaultdict(list)
    for r in p20a3_recs:
        if r["method"] == BaselineMethod.REGULARIZED_TRACE_REFERENCE.value:
            b = int(r["budget"])
            s = np.asarray(r["shots"], dtype=float)
            ref = np.asarray(configs[b].budget(Method.GUARDED).reference(int(r["checkpoint"])), dtype=float)
            reg_moved[b].append(float(np.sum(np.abs(s - ref)) / 2.0))

    sw_moved = defaultdict(list)
    for r in p20a2_recs:
        b = int(r["budget"])
        s = np.asarray(r["shots"], dtype=float)
        ref = np.asarray(configs[b].budget(Method.PRACTICAL_UNIFORM).reference(int(r["checkpoint"])), dtype=float)
        sw_moved[b].append(float(np.sum(np.abs(s - ref)) / 2.0))

    binding_rows = []
    for b in BUDGETS:
        sl = np.asarray(by_budget_slack[b], dtype=float)
        wc = np.asarray(by_budget_wc[b], dtype=float)
        tol = np.asarray(by_budget_tol[b], dtype=float)
        mv = np.asarray(by_budget_moved[b], dtype=float)
        # Near-binding threshold: worst_change >= -1e-4 * sum(U/ref) (or slack <= 1e-4 * sum(U/ref)).
        scale = tol / 1e-10
        tight_1e4 = int(np.sum(wc >= -1e-4 * scale))
        tight_1e3 = int(np.sum(wc >= -1e-3 * scale))
        st_counts = by_budget_status[b]
        binding_rows.append({
            "budget": b,
            "rounds": int(sum(st_counts.values())),
            "status_guarded": st_counts.get("guarded", 0),
            "status_forced_uniform": st_counts.get("forced_uniform", 0),
            "status_optimum_at_ref": st_counts.get("optimum_at_reference", 0),
            "status_numerical_fallback": st_counts.get("numerical_fallback", 0),
            "status_rounding_fallback": st_counts.get("rounding_fallback", 0),
            "worst_change_median": float(np.median(wc)),
            "worst_change_max": float(np.max(wc)),
            "slack_min": float(np.min(sl)),
            "slack_median": float(np.median(sl)),
            "slack_max": float(np.max(sl)),
            "near_binding_1e4_of_sumUref": tight_1e4,
            "near_binding_1e3_of_sumUref": tight_1e3,
            "guarded_l1_half_moved_mean": float(np.mean(mv)),
            "reg_trace_ref_l1_half_moved_mean": float(np.mean(reg_moved[b])),
            "static_weighted_l1_half_moved_mean": float(np.mean(sw_moved[b])),
            "guarded_moved_frac_of_prod": float(np.mean(mv) / (b - 608)),
            "reg_trace_moved_frac_of_prod": float(np.mean(reg_moved[b]) / (b - 608)),
        })

    # 4. Causal vs. observed conditional MSE decomposition.
    iso_by_b = {int(r["budget"]): r for r in _read_csv(P20A2_DIR / "matched-production-isolation.csv")}
    decomp_rows = []
    for b in BUDGETS:
        g_cm = float(a4_methods[(b, GUARD.value)]["conditional_mse_mean"])
        sw_cm = float(a4_methods[(b, BaselineMethod.STATIC_WEIGHTED.value)]["conditional_mse_mean"])
        sw_iso_cm = float(iso_by_b[b]["static_matched_prod_cond_mse_mean"])
        rp_cm = float(a4_methods[(b, BaselineMethod.PRACTICAL_REGULARIZED_TRACE.value)]["conditional_mse_mean"])
        rr_cm = float(a4_methods[(b, BaselineMethod.REGULARIZED_TRACE_REFERENCE.value)]["conditional_mse_mean"])

        # Guarded - Static Weighted = (sw_iso - sw) [overhead] + (g - sw_iso) [allocation]
        sw_total = g_cm - sw_cm
        sw_overhead = sw_iso_cm - sw_cm
        sw_alloc = g_cm - sw_iso_cm
        check(abs((sw_overhead + sw_alloc) - sw_total) < 1e-12, "SW decomposition mismatch")

        # Guarded - Practical Reg Trace = (rr - rp) [128-shot direction overhead] + (g - rr) [guard + plug-in]
        rt_total = g_cm - rp_cm
        rt_overhead = rr_cm - rp_cm
        rt_guard_plugin = g_cm - rr_cm
        check(abs((rt_overhead + rt_guard_plugin) - rt_total) < 1e-12, "RT decomposition mismatch")

        decomp_rows.append({
            "budget": b,
            "guarded_minus_static_weighted_total": sw_total,
            "sw_overhead_512_shots": sw_overhead,
            "sw_overhead_share_pct": 100.0 * sw_overhead / sw_total if sw_total != 0 else 0.0,
            "sw_allocation_at_matched_prod": sw_alloc,
            "sw_alloc_share_pct": 100.0 * sw_alloc / sw_total if sw_total != 0 else 0.0,
            "guarded_minus_prac_reg_trace_total": rt_total,
            "rt_overhead_128_dir_shots": rt_overhead,
            "rt_overhead_share_pct": 100.0 * rt_overhead / rt_total if rt_total != 0 else 0.0,
            "rt_guard_plus_plugin_at_matched_prod": rt_guard_plugin,
            "rt_guard_plus_plugin_share_pct": 100.0 * rt_guard_plugin / rt_total if rt_total != 0 else 0.0,
        })

    ci_summary = {
        "pilot_shots_per_cell": m_pilot,
        "family_size": n_cells,
        "round_delta": 0.05,
        "cell_delta": cell_delta,
        "paired_blocks_audited": rounds_total,
        "prob_width_mean": float(np.mean(all_p_widths)),
        "prob_width_median": float(np.median(all_p_widths)),
        "prob_width_min": float(np.min(all_p_widths)),
        "prob_width_max": float(np.max(all_p_widths)),
        "var_width_mean": float(np.mean(all_v_widths)),
        "var_width_median": float(np.median(all_v_widths)),
        "var_width_min": float(np.min(all_v_widths)),
        "var_width_max": float(np.max(all_v_widths)),
        "frac_cells_var_hi_eq_1": float(np.mean(all_var_hi_eq_1)),
        "rounds_all_48_cells_var_hi_eq_1": rounds_all_cells_hi_1,
    }

    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "overhead-quantification.csv", overhead_rows)
    _write_csv(output / "constraint-binding.csv", binding_rows)
    _write_csv(output / "ci-widths-lookup.csv", cp_lookup)
    _write_csv(output / "cost-decomposition.csv", decomp_rows)

    summary = {
        "phase": "21B1",
        "title": "Certification cost, constraint binding, and CI-width audit",
        "new_sampled_shots": 0,
        "test_scoring_calls": 0,
        "ci_width_summary": ci_summary,
        "unavailable_information": [
            "Per-round guard worst_change, tolerance, and pilot CI widths were not persisted to disk in Phases 20B and 20D (only aggregate coverage/violation/fallback counts were stored).",
            "No exact-gradient (infinite-shot) end-to-end training curve exists in the repository; do NOT infer an expressivity ceiling from similar AP across finite-shot methods.",
            "Guarded vs. regularized_trace_reference at matched production budget differs in BOTH the directional box guard AND plug-in vs. Laplace variance objective.",
            "Phase 20A2/20A3 runtimes were recorded in separate non-interleaved sessions from Phase 19 (use Phase 20B for interleaved runtime ratios).",
        ],
        "new_literature_verified_metadata": [
            {
                "id": "arXiv:2508.15998",
                "title": "Quantum Federated Learning: A Comprehensive Survey",
                "authors": "Dinh C. Nguyen, Md Raihan Uddin, Shaba Shaon, Ratun Rahman, Octavia Dobre, Dusit Niyato",
                "submitted": "2025-08-21",
                "url": "https://arxiv.org/abs/2508.15998",
                "access": "primary arXiv abstract metadata verified; full PDF not downloaded locally",
            },
            {
                "id": "arXiv:2606.09734",
                "title": "Adaptive directional gradients for parameterised quantum circuits",
                "authors": "Brian Coyle, Snehal Raj, Virag Umathe, El Amine Cherrat, Elham Kashefi",
                "submitted": "2026-06-08",
                "url": "https://arxiv.org/abs/2606.09734",
                "access": "primary arXiv abstract metadata verified; full PDF not downloaded locally",
            },
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "manifest.json").write_bytes(encoded({
        "phase": "21B1",
        "new_sampled_shots": 0,
        "test_scoring_calls": 0,
        "source_phase19_manifest_sha256": digest(file_bytes(P19_DIR / "manifest.json")),
    }))
    print(json.dumps({
        "ci_width_summary": ci_summary,
        "new_sampled_shots": 0,
        "output": output.as_posix(),
    }, indent=2))
    return summary


if __name__ == "__main__":
    run_audit()
