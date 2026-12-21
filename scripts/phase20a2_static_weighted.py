"""Run and analyze the Phase 20A2 static p_i-weighted baseline paired to Phase 19."""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from foqfl.config import BaselineMethod, Method
from foqfl.federated import measure_round
from foqfl.gradients import coefficients
from foqfl.quantum import simulation_scope
from foqfl.scheduler import static_weighted_counts

from .build_manuscript import check, digest, encoded, file_bytes, read
from .phase19_analysis import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, interval, rates
from .phase19_sweep import (
    BUDGETS,
    GUARD,
    HARM_EPSILON,
    MATCHED,
    OUTPUT as SWEEP_DIR,
    PRACTICAL,
    REPEATS,
    chunk_path,
    frozen_inputs,
    read_chunk,
)

OUTPUT = Path("results/phase20a2-static-weighted")
STATIC = BaselineMethod.STATIC_WEIGHTED.value
METRICS = ("mse", "conditional_mse", "directional_variance", "runtime_ms")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_phase20a2(output: Path = OUTPUT) -> dict:
    manifest, configs, data, hospitals = frozen_inputs()
    p19_manifest = read(SWEEP_DIR / "manifest.json")
    cur_manifest = json.loads(encoded(manifest))
    for key in cur_manifest:
        if key == "code_version":
            continue
        check(cur_manifest[key] == p19_manifest[key], f"Phase 19 manifest mismatch at {key}")
    p19_verified = read(SWEEP_DIR / "verified.json")
    p19_rows = p19_verified["rows"]
    seeds = list(manifest["fixed_config"]["seeds"])
    config0 = configs[BUDGETS[0]]
    shape = (config0.clients * config0.batch_size, config0.angles, 2)
    client = np.repeat(np.arange(config0.clients), config0.batch_size)
    n_cells = int(np.prod(shape))

    new_rows = []
    iso_rows = []
    stage_totals = Counter()
    total_runtime_s = 0.0
    t_start = perf_counter()

    for anchor in manifest["anchors"]:
        seed, index = anchor["seed"], anchor["checkpoint"]
        theta = np.asarray(anchor["theta"], dtype=float)
        weights = np.asarray(anchor["weights"], dtype=float)
        c, _, _ = coefficients(client, weights)

        # Load Phase 19 chunk strictly for pairing verification, direction unit, and offline oracle diagnostics.
        doc = read_chunk(chunk_path(SWEEP_DIR, anchor))
        exact = doc["exact"]
        f_true = np.asarray(exact["forward"], dtype=float)
        shifted_true = np.asarray(exact["shifted"], dtype=float)
        labels = np.asarray(exact["labels"], dtype=float)
        g_true = (shifted_true[..., 0] - shifted_true[..., 1]) / 2.0
        target = np.sum((c * (f_true - labels))[:, None] * g_true, axis=0)

        # Index Phase 19 Guarded anchors by (budget, repeat) for exact pairing & direction.
        guarded_ref = {}
        for rec in doc["records"]:
            if rec["round"]["method"] == GUARD.value:
                guarded_ref[(int(rec["budget"]), int(rec["round"]["replicate"]))] = rec["round"]

        for budget in BUDGETS:
            cfg = configs[budget]
            plan_practical = cfg.budget(BaselineMethod.STATIC_WEIGHTED)
            plan_matched = cfg.budget(GUARD)
            counts_matched_prod = static_weighted_counts(
                weights, plan_matched.production, n_cells,
                minimum=cfg.min_production_per_sign, round_index=index,
            ).reshape(shape)

            for repeat in range(REPEATS):
                g_row = guarded_ref[(budget, repeat)]
                expected_fwd = g_row["forward_positive_counts"]
                a_unit = g_row["direction"]["unit"]
                a_arr = None if a_unit is None else np.asarray(a_unit, dtype=float)

                started = perf_counter()
                with simulation_scope() as scope:
                    result = measure_round(
                        scope.sampled, cfg, data, hospitals, theta, seed,
                        BaselineMethod.STATIC_WEIGHTED, round_index=index, replicate=repeat,
                    )
                    stats = scope.stats
                elapsed = perf_counter() - started
                total_runtime_s += elapsed

                row = result.summary
                check(stats.measurement_shots == result.ledger.total_shots == budget,
                      "measured shot accounting mismatch")
                check(stats.diagnostic_settings == 0, "unexpected diagnostic settings")
                check(row["discarded_shots"] == 0, "static_weighted must not discard shots")
                check(row["actual_stage_shots"]["pilot"] == 0
                      and row["actual_stage_shots"]["validation_forward"] == 0
                      and row["actual_stage_shots"]["validation_shift"] == 0
                      and row["actual_stage_shots"]["production"] == plan_practical.production,
                      "unexpected stage shots for static_weighted")
                check(row["forward_positive_counts"] == expected_fwd,
                      "forward stream unpaired with Phase 19")
                check(row["batch_digest"] == anchor["batch_digest"],
                      "batch digest mismatch with Phase 19")
                check(row["weights"] == anchor["weights"],
                      "weights mismatch with Phase 19")

                counts = np.asarray(row["allocation"]["shots"], dtype=np.int64).reshape(shape)
                check(int(counts.sum()) == plan_practical.production
                      and int(counts.min()) >= cfg.min_production_per_sign,
                      "invalid static_weighted shot counts")

                stage_totals.update(row["actual_stage_shots"])
                r_vec = result.residual.values
                fwd_err = np.sum((c * (result.residual.forward.mean - f_true))[:, None] * g_true, axis=0)
                fwd_err_sq = float(fwd_err @ fwd_err)
                scale = ((c * r_vec) / 2.0)[:, None, None] ** 2
                var_cell = scale * (1.0 - shifted_true ** 2) / counts
                dir_var = None if a_arr is None else float(np.sum(var_cell * a_arr[None, :, None] ** 2))
                grad = np.asarray(row["gradient"], dtype=float)
                error = grad - target

                # Same-production-budget offline isolation diagnostic (0 new sampled shots).
                var_iso = scale * (1.0 - shifted_true ** 2) / counts_matched_prod
                dir_iso = None if a_arr is None else float(np.sum(var_iso * a_arr[None, :, None] ** 2))
                iso_rows.append({
                    "budget": budget,
                    "seed": seed,
                    "checkpoint": index,
                    "repeat": repeat,
                    "production_matched": plan_matched.production,
                    "conditional_mse": float(fwd_err_sq + np.sum(var_iso)),
                    "true_var": float(np.sum(var_iso)),
                    "fwd_err_sq": fwd_err_sq,
                    "directional_variance": dir_iso,
                    "n_at_min": int(np.sum(counts_matched_prod == cfg.min_production_per_sign)),
                })

                new_rows.append({
                    "budget": budget,
                    "seed": seed,
                    "checkpoint": index,
                    "repeat": repeat,
                    "method": STATIC,
                    "mse": float(error @ error),
                    "conditional_mse": float(fwd_err_sq + np.sum(var_cell)),
                    "fwd_err_sq": fwd_err_sq,
                    "true_var": float(np.sum(var_cell)),
                    "directional_variance": dir_var,
                    "runtime_seconds": elapsed,
                    "stages": row["actual_stage_shots"],
                    "discarded_shots": 0,
                    "n_at_min": int(np.sum(counts == cfg.min_production_per_sign)),
                    "allocation_status": row["allocation"]["status"],
                    "fallback": False,
                    "at_reference": row["allocation"]["shots"] == row["allocation"]["reference"],
                    "shots": row["allocation"]["shots"],
                })

    wall_seconds = perf_counter() - t_start

    # Attach directional increase indicators vs Phase 19 Uniform comparators.
    p19_by_key = {
        (r["budget"], r["seed"], r["checkpoint"], r["repeat"], r["method"]): r
        for r in p19_rows
    }
    for row in new_rows:
        for ref in (MATCHED, PRACTICAL):
            ref_row = p19_by_key[(row["budget"], row["seed"], row["checkpoint"], row["repeat"], ref.value)]
            ref_dv = ref_row["directional_variance"]
            dv = row["directional_variance"]
            row[f"increase_vs_{ref.value}"] = None if ref_dv is None else (dv - ref_dv > HARM_EPSILON)

    # Combine with reused Phase 19 rows for paired seed-block bootstrap comparisons.
    all_methods = [m.value for m in Method] + [STATIC]
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(seeds), size=(BOOTSTRAP_REPLICATES, len(seeds)))

    methods_csv = []
    paired_csv = []
    iso_csv = []
    by_budget = {}

    for budget in BUDGETS:
        p19_b = [r for r in p19_rows if r["budget"] == budget]
        sw_b = [r for r in new_rows if r["budget"] == budget]
        iso_b = [r for r in iso_rows if r["budget"] == budget]
        combined_b = p19_b + sw_b

        blocks = {}
        stats = {}
        for mval in all_methods:
            arm = [r for r in combined_b if r["method"] == mval]
            check(len(arm) == len(seeds) * 3 * REPEATS, f"incomplete arm {mval} at {budget}")
            by_seed = {s: [r for r in arm if r["seed"] == s] for s in seeds}
            seed_vals = {
                metric: [
                    float(np.median([r["runtime_seconds"] * 1000 for r in grp]))
                    if metric == "runtime_ms"
                    else float(np.mean([r[metric] for r in grp if r[metric] is not None]))
                    for grp in by_seed.values()
                ]
                for metric in METRICS
            }
            blocks[mval] = seed_vals
            stages = {k: sum(r["stages"][k] for r in arm) for k in arm[0]["stages"]}
            inc_matched = rates(r[f"increase_vs_{MATCHED.value}"] for r in arm)
            inc_practical = rates(r[f"increase_vs_{PRACTICAL.value}"] for r in arm)
            stat = {
                "metrics": {k: interval(v, draws) for k, v in seed_vals.items()},
                "rounds": len(arm),
                "shots": sum(stages.values()),
                "discarded_shots": sum(r["discarded_shots"] for r in arm),
                "production_per_round": stages["production"] / len(arm),
                "increases_vs_matched_uniform": inc_matched,
                "increases_vs_practical_uniform": inc_practical,
                "source": "new_phase20a2" if mval == STATIC else "reused_phase19",
            }
            stats[mval] = stat
            flat = {
                "budget": budget,
                "method": mval,
                "source": stat["source"],
                "rounds": stat["rounds"],
                "shots": stat["shots"],
                "discarded_shots": stat["discarded_shots"],
                "production_per_round": stat["production_per_round"],
            }
            for metric in METRICS:
                for field_name, val in stat["metrics"][metric].items():
                    flat[f"{metric}_{field_name}"] = val
            flat["inc_vs_matched_events"] = inc_matched["events"]
            flat["inc_vs_matched_eligible"] = inc_matched["eligible"]
            flat["inc_vs_matched_rate"] = inc_matched["rate"]
            flat["inc_vs_practical_events"] = inc_practical["events"]
            flat["inc_vs_practical_eligible"] = inc_practical["eligible"]
            flat["inc_vs_practical_rate"] = inc_practical["rate"]
            methods_csv.append(flat)

        # Paired contrasts (all whole-seed paired bootstrap).
        contrast_pairs = [
            (STATIC, PRACTICAL.value),
            (GUARD.value, STATIC),
            (STATIC, MATCHED.value),
            (STATIC, Method.TRACE_REFERENCE.value),
            (STATIC, Method.PRACTICAL_TRACE.value),
        ]
        paired_budget = {}
        for a_name, b_name in contrast_pairs:
            key = f"{a_name}_minus_{b_name}"
            res = {
                metric: interval(np.asarray(blocks[a_name][metric]) - np.asarray(blocks[b_name][metric]), draws)
                for metric in METRICS
            }
            paired_budget[key] = res
            row_p = {"budget": budget, "contrast": key}
            for metric in METRICS:
                for field_name, val in res[metric].items():
                    row_p[f"{metric}_{field_name}"] = val
            paired_csv.append(row_p)

        # Offline matched-production isolation summary.
        iso_by_seed = {s: [r for r in iso_b if r["seed"] == s] for s in seeds}
        iso_cond = [float(np.mean([r["conditional_mse"] for r in grp])) for grp in iso_by_seed.values()]
        iso_var = [float(np.mean([r["true_var"] for r in grp])) for grp in iso_by_seed.values()]
        iso_dv = [float(np.mean([r["directional_variance"] for r in grp if r["directional_variance"] is not None]))
                  for grp in iso_by_seed.values()]
        iso_ci_cond = interval(iso_cond, draws)
        iso_ci_dv = interval(iso_dv, draws)
        g_cond = blocks[GUARD.value]["conditional_mse"]
        u_cond = blocks[MATCHED.value]["conditional_mse"]
        g_minus_iso = interval(np.asarray(g_cond) - np.asarray(iso_cond), draws)
        iso_minus_u = interval(np.asarray(iso_cond) - np.asarray(u_cond), draws)
        iso_csv.append({
            "budget": budget,
            "production_per_round": iso_b[0]["production_matched"],
            "static_matched_prod_cond_mse_mean": iso_ci_cond["mean"],
            "static_matched_prod_cond_mse_low": iso_ci_cond["low"],
            "static_matched_prod_cond_mse_high": iso_ci_cond["high"],
            "static_matched_prod_true_var_mean": float(np.mean(iso_var)),
            "static_matched_prod_dir_var_mean": iso_ci_dv["mean"],
            "static_matched_prod_dir_var_low": iso_ci_dv["low"],
            "static_matched_prod_dir_var_high": iso_ci_dv["high"],
            "guarded_minus_static_matched_prod_cond_mse_mean": g_minus_iso["mean"],
            "guarded_minus_static_matched_prod_cond_mse_low": g_minus_iso["low"],
            "guarded_minus_static_matched_prod_cond_mse_high": g_minus_iso["high"],
            "static_matched_prod_minus_matched_uniform_cond_mse_mean": iso_minus_u["mean"],
            "static_matched_prod_minus_matched_uniform_cond_mse_low": iso_minus_u["low"],
            "static_matched_prod_minus_matched_uniform_cond_mse_high": iso_minus_u["high"],
            "n_at_min_mean": float(np.mean([r["n_at_min"] for r in iso_b])),
        })

        by_budget[str(budget)] = {"methods": stats, "paired": paired_budget}

    total_new_shots = int(sum(stage_totals.values()))
    check(total_new_shots == sum(BUDGETS) * len(manifest["anchors"]) * REPEATS,
          "total new shot accounting mismatch")

    output.mkdir(parents=True, exist_ok=True)
    run_manifest = {
        "phase": "20A2",
        "method": STATIC,
        "source_phase19_manifest_sha256": digest(file_bytes(SWEEP_DIR / "manifest.json")),
        "source_phase19_verified_sha256": digest(file_bytes(SWEEP_DIR / "verified.json")),
        "budgets": list(BUDGETS),
        "anchors": len(manifest["anchors"]),
        "repeats": REPEATS,
        "new_measured_rounds": len(new_rows),
        "new_sampled_shots": total_new_shots,
        "new_stage_shots": dict(stage_totals),
        "new_discarded_shots": 0,
        "reused_phase19_rounds": len(p19_rows),
        "matched_production_isolation_new_shots": 0,
        "summed_round_runtime_seconds": total_runtime_s,
        "wall_seconds": wall_seconds,
        "test_scoring_calls": 0,
        "runtime_caveat": (
            "static_weighted runtime was recorded in a separate execution session from Phase 19 "
            "and was not interleaved in the rotating Phase 19 method loop."
        ),
    }
    (output / "manifest.json").write_bytes(encoded(run_manifest))
    records_bytes = json.dumps(new_rows, separators=(",", ":"), allow_nan=False).encode()
    (output / "records.json.gz").write_bytes(gzip.compress(records_bytes, compresslevel=2, mtime=0))
    _write_csv(output / "methods.csv", methods_csv)
    _write_csv(output / "paired.csv", paired_csv)
    _write_csv(output / "matched-production-isolation.csv", iso_csv)
    summary = {
        "manifest": run_manifest,
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "replicates": BOOTSTRAP_REPLICATES,
            "unit": "whole seed block (3 checkpoints x 10 repeats)",
            "level": 0.95,
        },
        "by_budget": by_budget,
        "matched_production_isolation": iso_csv,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "new_measured_rounds": run_manifest["new_measured_rounds"],
        "new_sampled_shots": run_manifest["new_sampled_shots"],
        "new_stage_shots": run_manifest["new_stage_shots"],
        "wall_seconds": round(wall_seconds, 2),
        "output": output.as_posix(),
    }, indent=2))
    return summary


if __name__ == "__main__":
    run_phase20a2()
