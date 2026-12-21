"""Offline Phase 20A1 diagnostic audit of trace MSE degradation in Phase 19."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from foqfl.config import Method
from foqfl.gradients import SharedResidual, ShiftSamples, coefficients
from foqfl.protection import summarize_pilots
from foqfl.sampling import Stage
from foqfl.scheduler import _bounds, _round_counts, _sqrt_continuous, trace_objective

from .build_manuscript import check, digest, encoded, file_bytes
from .phase19_sweep import (
    BUDGETS,
    METHODS,
    OUTPUT as SWEEP_DIR,
    chunk_path,
    frozen_inputs,
    read_chunk,
    recorded_shots,
)

OUTPUT = Path("results/phase20a1-trace-diagnosis")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def run_diagnosis(output: Path = OUTPUT) -> dict:
    manifest, configs, _, _ = frozen_inputs()
    check(file_bytes(SWEEP_DIR / "manifest.json") == encoded(manifest),
          "Phase 19 manifest differs from frozen inputs")

    client_sizes = np.round(np.asarray(manifest["anchors"][0]["weights"]) * manifest["pool_sizes"]["train"]).astype(int)
    weights_ref = np.asarray(manifest["anchors"][0]["weights"], dtype=float)
    # Check weight uniformity across all anchors
    all_weights_match = all(
        np.allclose(anchor["weights"], weights_ref, rtol=0, atol=1e-15)
        for anchor in manifest["anchors"]
    )

    stats = defaultdict(list)
    client_stats = defaultdict(list)
    solver_checks = Counter()
    rounding_gaps = defaultdict(list)
    zero_trace_rounds = defaultdict(int)
    example_cases = []

    config0 = configs[BUDGETS[0]]
    shape = (config0.clients * config0.batch_size, config0.angles, 2)
    n_cells = int(np.prod(shape))
    client = np.repeat(np.arange(config0.clients), config0.batch_size)
    cell_client = np.repeat(client, config0.angles * 2)

    for anchor in manifest["anchors"]:
        path = chunk_path(SWEEP_DIR, anchor)
        doc = read_chunk(path)
        exact = doc["exact"]
        f_true = np.asarray(exact["forward"], dtype=float)
        shifted_true = np.asarray(exact["shifted"], dtype=float)
        labels = np.asarray(exact["labels"], dtype=float)
        c, _, w = coefficients(client, anchor["weights"])
        g_true = (shifted_true[..., 0] - shifted_true[..., 1]) / 2.0
        target = np.sum((c * (f_true - labels))[:, None] * g_true, axis=0)
        true_var_factor = (1.0 - shifted_true**2).ravel()

        # Check exact pilot outcomes exist per (budget, repeat)
        for record in doc["records"]:
            row = record["round"]
            budget = int(record["budget"])
            method = row["method"]
            cfg = configs[budget]
            plan_budget = cfg.budget(Method(method))
            minimum = cfg.min_production_per_sign
            production = plan_budget.production
            alloc = row["allocation"]
            shots = np.asarray(alloc["shots"], dtype=np.int64)
            check(shots.shape == (n_cells,), "unexpected shot shape")
            check(int(shots.sum()) == production, "shot sum != production")
            check(int(shots.min()) >= minimum, "shot below minimum")
            check(row["total_shots"] == budget, "total_shots != budget")

            ledger = record["ledger"]
            # Reconstruct forward & optional pilot counts directly from ledger
            fwd_plus = []
            fwd_n = []
            pilot_plus = []
            pilot_n = []
            for entry in ledger:
                ctx = entry.get("context")
                if not ctx:
                    continue
                if ctx["stage"] == Stage.TRAIN_FORWARD.value:
                    fwd_plus.append(entry["plus_counts"])
                    fwd_n.append(entry["actual_shots"])
                elif ctx["stage"] == Stage.PILOT.value:
                    pilot_plus.append(entry["plus_counts"])
                    pilot_n.append(entry["actual_shots"])
            fwd_plus = np.asarray(fwd_plus, dtype=float)
            fwd_n = np.asarray(fwd_n, dtype=float)
            fwd_mean = 2.0 * (fwd_plus / fwd_n) - 1.0
            r = fwd_mean - labels
            fwd_err_vec = np.sum((c * (fwd_mean - f_true))[:, None] * g_true, axis=0)
            fwd_err_sq = float(fwd_err_vec @ fwd_err_vec)

            k_scale = np.broadcast_to(((c * r) / 2.0)[:, None, None], shape).ravel() ** 2
            v_true = k_scale * true_var_factor
            true_var_cell = v_true / shots
            total_true_var = float(true_var_cell.sum())
            grad = np.asarray(row["gradient"], dtype=float)
            emp_mse = float(np.sum((grad - target) ** 2))
            cond_mse = fwd_err_sq + total_true_var

            at_min = shots == minimum
            n_at_min = int(at_min.sum())
            var_at_min = float(true_var_cell[at_min].sum())
            residual_zero_cell = np.broadcast_to((r == 0)[:, None, None], shape).ravel()

            entry_stats = {
                "emp_mse": emp_mse,
                "cond_mse": cond_mse,
                "fwd_err_sq": fwd_err_sq,
                "total_true_var": total_true_var,
                "n_at_min": n_at_min,
                "var_at_min": var_at_min,
                "var_at_min_share": var_at_min / total_true_var if total_true_var > 0 else 0.0,
                "n_resid_zero": int(residual_zero_cell.sum()),
                "shots_max": int(shots.max()),
                "shots_min": int(shots.min()),
                "production": production,
            }

            if pilot_plus:
                k = np.asarray(pilot_plus, dtype=float)
                m = np.asarray(pilot_n, dtype=float)
                qhat = k / m
                fhat = 2.0 * qhat - 1.0
                var_pt = 1.0 - fhat**2
                v_hat = k_scale * var_pt

                pilot_zero = var_pt == 0.0
                pilot_zero_nonzero_resid = pilot_zero & (~residual_zero_cell)
                vhat_zero = v_hat == 0.0
                vhat_zero_at_min = vhat_zero & at_min
                pz_at_min = pilot_zero_nonzero_resid & at_min

                entry_stats.update({
                    "n_pilot_k0": int(np.sum(k == 0)),
                    "n_pilot_km": int(np.sum(k == m)),
                    "n_pilot_zero": int(pilot_zero.sum()),
                    "n_pilot_zero_nz_resid": int(pilot_zero_nonzero_resid.sum()),
                    "n_vhat_zero": int(vhat_zero.sum()),
                    "n_vhat_zero_at_min": int(vhat_zero_at_min.sum()),
                    "n_pz_at_min": int(pz_at_min.sum()),
                    "var_from_pilot_zero": float(true_var_cell[pilot_zero_nonzero_resid].sum()),
                    "var_from_pz_share": (
                        float(true_var_cell[pilot_zero_nonzero_resid].sum()) / total_true_var
                        if total_true_var > 0 else 0.0
                    ),
                    "var_from_vhat_pos_at_min": float(true_var_cell[(~vhat_zero) & at_min].sum()),
                    "var_from_above_min": float(true_var_cell[~at_min].sum()),
                })

                if method in (Method.TRACE_REFERENCE.value, Method.PRACTICAL_TRACE.value):
                    solver_checks["trace_rounds"] += 1
                    _, min_b, caps = _bounds(production, n_cells, minimum, None)
                    cont = _sqrt_continuous(v_hat, production, min_b, caps)
                    recomputed = _round_counts(cont, v_hat, production, min_b, caps)
                    if np.array_equal(recomputed, shots):
                        solver_checks["recomputed_exact_match"] += 1
                    else:
                        solver_checks["recomputed_mismatch"] += 1
                    if not np.any(v_hat):
                        zero_trace_rounds[(budget, method)] += 1
                    cont_obj = trace_objective(v_hat, cont)
                    int_obj = trace_objective(v_hat, shots)
                    if cont_obj > 0:
                        rounding_gaps[(budget, method)].append((int_obj - cont_obj) / cont_obj)
                    if alloc["status"] != "unguarded":
                        solver_checks[f"non_unguarded_{alloc['status']}"] += 1

                    # Offline exact oracle sqrt using SAME production budget
                    oracle_cont = _sqrt_continuous(v_true, production, min_b, caps)
                    oracle_shots = _round_counts(oracle_cont, v_true, production, min_b, caps)
                    oracle_var = float(np.sum(v_true / oracle_shots))
                    entry_stats["oracle_sqrt_true_var"] = oracle_var
                    entry_stats["oracle_sqrt_cond_mse"] = fwd_err_sq + oracle_var

                    # Offline counterfactual: Laplace-smoothed pilot q=(k+1)/(m+2)
                    q_lap = (k + 1.0) / (m + 2.0)
                    v_lap = k_scale * (4.0 * q_lap * (1.0 - q_lap))
                    lap_cont = _sqrt_continuous(v_lap, production, min_b, caps)
                    lap_shots = _round_counts(lap_cont, v_lap, production, min_b, caps)
                    lap_var = float(np.sum(v_true / lap_shots))
                    entry_stats["laplace_trace_true_var"] = lap_var
                    entry_stats["laplace_trace_cond_mse"] = fwd_err_sq + lap_var
                    entry_stats["laplace_n_at_min"] = int(np.sum(lap_shots == minimum))

                    # Capture a few dramatic 20k failure examples
                    if (
                        budget == 20000
                        and method == Method.PRACTICAL_TRACE.value
                        and len(example_cases) < 5
                        and float(true_var_cell[pilot_zero_nonzero_resid].sum()) > 0.05
                    ):
                        worst_idx = int(np.argmax(true_var_cell))
                        example_cases.append({
                            "seed": anchor["seed"],
                            "checkpoint": anchor["checkpoint"],
                            "repeat": row["replicate"],
                            "budget": budget,
                            "method": method,
                            "total_true_var": total_true_var,
                            "fwd_err_sq": fwd_err_sq,
                            "var_from_pilot_zero": float(true_var_cell[pilot_zero_nonzero_resid].sum()),
                            "n_pilot_zero_nz_resid": int(pilot_zero_nonzero_resid.sum()),
                            "n_at_min": n_at_min,
                            "worst_cell": {
                                "idx": worst_idx,
                                "client": int(cell_client[worst_idx]),
                                "client_weight": float(w[cell_client[worst_idx]]),
                                "shots": int(shots[worst_idx]),
                                "pilot_k": int(k[worst_idx]),
                                "pilot_m": int(m[worst_idx]),
                                "var_pt": float(var_pt[worst_idx]),
                                "true_var_factor": float(true_var_factor[worst_idx]),
                                "true_var_contrib": float(true_var_cell[worst_idx]),
                                "residual": float(r[cell_client[worst_idx]]),
                            },
                        })

                for ci in range(config0.clients):
                    mask = cell_client == ci
                    client_stats[(budget, method, ci)].append({
                        "weight": float(w[ci]),
                        "mean_shots": float(shots[mask].mean()),
                        "n_at_min": int(at_min[mask].sum()),
                        "n_pilot_zero": int(pilot_zero[mask].sum()),
                        "n_pilot_zero_nz_resid": int(pilot_zero_nonzero_resid[mask].sum()),
                        "true_var": float(true_var_cell[mask].sum()),
                        "var_from_pilot_zero": float(true_var_cell[mask & pilot_zero_nonzero_resid].sum()),
                    })
            else:
                for ci in range(config0.clients):
                    mask = cell_client == ci
                    client_stats[(budget, method, ci)].append({
                        "weight": float(w[ci]),
                        "mean_shots": float(shots[mask].mean()),
                        "n_at_min": int(at_min[mask].sum()),
                        "n_pilot_zero": None,
                        "n_pilot_zero_nz_resid": None,
                        "true_var": float(true_var_cell[mask].sum()),
                        "var_from_pilot_zero": None,
                    })

            stats[(budget, method)].append(entry_stats)

    by_budget_method = []
    for budget in BUDGETS:
        for method in METHODS:
            mval = method.value
            rows = stats[(budget, mval)]
            rec = {
                "budget": budget,
                "method": mval,
                "rounds": len(rows),
                "production_per_round": rows[0]["production"],
                "emp_mse_mean": float(np.mean([r["emp_mse"] for r in rows])),
                "cond_mse_mean": float(np.mean([r["cond_mse"] for r in rows])),
                "fwd_err_sq_mean": float(np.mean([r["fwd_err_sq"] for r in rows])),
                "true_var_mean": float(np.mean([r["total_true_var"] for r in rows])),
                "n_at_min_mean": float(np.mean([r["n_at_min"] for r in rows])),
                "n_at_min_frac": float(np.mean([r["n_at_min"] / n_cells for r in rows])),
                "var_at_min_mean": float(np.mean([r["var_at_min"] for r in rows])),
                "var_at_min_share_mean": float(np.mean([r["var_at_min_share"] for r in rows])),
                "n_resid_zero_mean": float(np.mean([r["n_resid_zero"] for r in rows])),
                "shots_max_mean": float(np.mean([r["shots_max"] for r in rows])),
            }
            if "n_pilot_zero" in rows[0]:
                rec.update({
                    "n_pilot_k0_mean": float(np.mean([r["n_pilot_k0"] for r in rows])),
                    "n_pilot_km_mean": float(np.mean([r["n_pilot_km"] for r in rows])),
                    "n_pilot_zero_mean": float(np.mean([r["n_pilot_zero"] for r in rows])),
                    "n_pilot_zero_nz_resid_mean": float(np.mean([r["n_pilot_zero_nz_resid"] for r in rows])),
                    "n_vhat_zero_mean": float(np.mean([r["n_vhat_zero"] for r in rows])),
                    "n_vhat_zero_at_min_mean": float(np.mean([r["n_vhat_zero_at_min"] for r in rows])),
                    "n_pz_at_min_mean": float(np.mean([r["n_pz_at_min"] for r in rows])),
                    "var_from_pilot_zero_mean": float(np.mean([r["var_from_pilot_zero"] for r in rows])),
                    "var_from_pz_share_mean": float(np.mean([r["var_from_pz_share"] for r in rows])),
                    "var_from_vhat_pos_at_min_mean": float(np.mean([r["var_from_vhat_pos_at_min"] for r in rows])),
                    "var_from_above_min_mean": float(np.mean([r["var_from_above_min"] for r in rows])),
                })
            else:
                for key in (
                    "n_pilot_k0_mean", "n_pilot_km_mean", "n_pilot_zero_mean",
                    "n_pilot_zero_nz_resid_mean", "n_vhat_zero_mean", "n_vhat_zero_at_min_mean",
                    "n_pz_at_min_mean", "var_from_pilot_zero_mean", "var_from_pz_share_mean",
                    "var_from_vhat_pos_at_min_mean", "var_from_above_min_mean",
                ):
                    rec[key] = ""
            if "oracle_sqrt_true_var" in rows[0]:
                gaps = rounding_gaps[(budget, mval)]
                rec.update({
                    "oracle_sqrt_true_var_mean": float(np.mean([r["oracle_sqrt_true_var"] for r in rows])),
                    "oracle_sqrt_cond_mse_mean": float(np.mean([r["oracle_sqrt_cond_mse"] for r in rows])),
                    "laplace_trace_true_var_mean": float(np.mean([r["laplace_trace_true_var"] for r in rows])),
                    "laplace_trace_cond_mse_mean": float(np.mean([r["laplace_trace_cond_mse"] for r in rows])),
                    "laplace_n_at_min_mean": float(np.mean([r["laplace_n_at_min"] for r in rows])),
                    "zero_vhat_rounds": zero_trace_rounds[(budget, mval)],
                    "rounding_rel_gap_mean": float(np.mean(gaps)) if gaps else 0.0,
                    "rounding_rel_gap_max": float(np.max(gaps)) if gaps else 0.0,
                })
            else:
                for key in (
                    "oracle_sqrt_true_var_mean", "oracle_sqrt_cond_mse_mean",
                    "laplace_trace_true_var_mean", "laplace_trace_cond_mse_mean",
                    "laplace_n_at_min_mean", "zero_vhat_rounds",
                    "rounding_rel_gap_mean", "rounding_rel_gap_max",
                ):
                    rec[key] = ""
            by_budget_method.append(rec)

    by_client = []
    for budget in BUDGETS:
        for method in METHODS:
            mval = method.value
            for ci in range(config0.clients):
                rows = client_stats[(budget, mval, ci)]
                has_pilot = rows[0]["n_pilot_zero"] is not None
                by_client.append({
                    "budget": budget,
                    "method": mval,
                    "client": ci,
                    "client_size": int(client_sizes[ci]),
                    "client_weight": float(rows[0]["weight"]),
                    "weight_sq": float(rows[0]["weight"] ** 2),
                    "mean_shots_per_cell": float(np.mean([r["mean_shots"] for r in rows])),
                    "n_at_min_mean": float(np.mean([r["n_at_min"] for r in rows])),
                    "n_pilot_zero_mean": float(np.mean([r["n_pilot_zero"] for r in rows])) if has_pilot else "",
                    "n_pilot_zero_nz_resid_mean": (
                        float(np.mean([r["n_pilot_zero_nz_resid"] for r in rows])) if has_pilot else ""
                    ),
                    "true_var_mean": float(np.mean([r["true_var"] for r in rows])),
                    "var_from_pilot_zero_mean": (
                        float(np.mean([r["var_from_pilot_zero"] for r in rows])) if has_pilot else ""
                    ),
                })

    solver_rows = [{"check": k, "count": int(v)} for k, v in sorted(solver_checks.items())]

    summary = {
        "phase": "20A1",
        "title": "Trace MSE degradation offline diagnosis",
        "source_sweep": str(SWEEP_DIR.as_posix()),
        "source_manifest_sha256": digest(file_bytes(SWEEP_DIR / "manifest.json")),
        "new_sampled_shots": 0,
        "all_anchors_identical_weights": all_weights_match,
        "client_sizes": client_sizes.tolist(),
        "client_weights": weights_ref.tolist(),
        "n_cells": n_cells,
        "pilot_shots_per_sign": config0.pilot_shots_per_sign,
        "min_production_per_sign": config0.min_production_per_sign,
        "solver_checks": dict(sorted(solver_checks.items())),
        "example_20k_failures": example_cases,
        "by_budget_method": by_budget_method,
    }

    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(output / "by-budget-method.csv", by_budget_method)
    _write_csv(output / "by-client.csv", by_client)
    _write_csv(output / "solver-accounting.csv", solver_rows)

    print(json.dumps({
        "solver_checks": summary["solver_checks"],
        "client_weights": summary["client_weights"],
        "new_sampled_shots": 0,
        "output": output.as_posix(),
    }, indent=2))
    return summary


if __name__ == "__main__":
    run_diagnosis()
