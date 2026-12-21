"""Run and analyze Phase 20A3 Laplace-smoothed trace baselines paired to Phase 19 & 20A2."""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from foqfl.config import BaselineMethod, Method
from foqfl.federated import measure_round
from foqfl.gradients import coefficients
from foqfl.quantum import simulation_scope
from foqfl.sampling import Stage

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
    recorded_shots,
)
from .phase19_sweep import _records

OUTPUT = Path("results/phase20a3-regularized-trace")
P20A2_DIR = Path("results/phase20a2-static-weighted")
REG_REF = BaselineMethod.REGULARIZED_TRACE_REFERENCE
REG_PRAC = BaselineMethod.PRACTICAL_REGULARIZED_TRACE
NEW_METHODS = (REG_REF, REG_PRAC)
STATIC = BaselineMethod.STATIC_WEIGHTED.value
METRICS = ("mse", "conditional_mse", "directional_variance", "runtime_ms")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_phase20a3(output: Path = OUTPUT) -> dict:
    manifest, configs, data, hospitals = frozen_inputs()
    p19_manifest = read(SWEEP_DIR / "manifest.json")
    cur_manifest = json.loads(encoded(manifest))
    for key in cur_manifest:
        if key == "code_version":
            continue
        check(cur_manifest[key] == p19_manifest[key], f"Phase 19 manifest mismatch at {key}")

    p19_rows = read(SWEEP_DIR / "verified.json")["rows"]
    p20a2_rows = json.loads(gzip.decompress(file_bytes(P20A2_DIR / "records.json.gz")))
    seeds = list(manifest["fixed_config"]["seeds"])
    config0 = configs[BUDGETS[0]]
    shape = (config0.clients * config0.batch_size, config0.angles, 2)
    client = np.repeat(np.arange(config0.clients), config0.batch_size)

    new_rows = []
    stage_totals = Counter()
    discarded_total = 0
    total_runtime_s = 0.0
    t_start = perf_counter()

    for anchor in manifest["anchors"]:
        seed, index = anchor["seed"], anchor["checkpoint"]
        theta = np.asarray(anchor["theta"], dtype=float)
        weights = np.asarray(anchor["weights"], dtype=float)
        c, _, _ = coefficients(client, weights)

        doc = read_chunk(chunk_path(SWEEP_DIR, anchor))
        exact = doc["exact"]
        f_true = np.asarray(exact["forward"], dtype=float)
        shifted_true = np.asarray(exact["shifted"], dtype=float)
        labels = np.asarray(exact["labels"], dtype=float)
        g_true = (shifted_true[..., 0] - shifted_true[..., 1]) / 2.0
        target = np.sum((c * (f_true - labels))[:, None] * g_true, axis=0)

        guarded_ref = {}
        for rec in doc["records"]:
            if rec["round"]["method"] == GUARD.value:
                b = int(rec["budget"])
                rep = int(rec["round"]["replicate"])
                pilots_plus = recorded_shots(_records(rec["ledger"]), Stage.PILOT, shape).plus_counts.tolist()
                guarded_ref[(b, rep)] = (rec["round"], pilots_plus)

        for budget in BUDGETS:
            cfg = configs[budget]
            for repeat in range(REPEATS):
                g_row, expected_pilots = guarded_ref[(budget, repeat)]
                expected_fwd = g_row["forward_positive_counts"]
                a_unit = g_row["direction"]["unit"]
                a_arr = None if a_unit is None else np.asarray(a_unit, dtype=float)

                for method in NEW_METHODS:
                    plan = cfg.budget(method)
                    started = perf_counter()
                    with simulation_scope() as scope:
                        result = measure_round(
                            scope.sampled, cfg, data, hospitals, theta, seed,
                            method, round_index=index, replicate=repeat,
                        )
                        stats = scope.stats
                    elapsed = perf_counter() - started
                    total_runtime_s += elapsed

                    row = result.summary
                    check(stats.measurement_shots == result.ledger.total_shots == budget,
                          "measured shot accounting mismatch")
                    check(stats.diagnostic_settings == 0, "unexpected diagnostic settings")
                    expected_discarded = 128 if method == REG_REF else 0
                    check(row["discarded_shots"] == expected_discarded, "unexpected discarded shots")
                    check(row["forward_positive_counts"] == expected_fwd,
                          "forward stream unpaired with Phase 19")
                    check(row["batch_digest"] == anchor["batch_digest"],
                          "batch digest mismatch with Phase 19")
                    check(row["weights"] == anchor["weights"],
                          "weights mismatch with Phase 19")
                    check(result.pilots is not None, "missing pilot summary")
                    check(result.pilots.positive_counts.tolist() == np.asarray(expected_pilots).ravel().tolist(),
                          "pilot stream unpaired with Phase 19")

                    counts = np.asarray(row["allocation"]["shots"], dtype=np.int64).reshape(shape)
                    check(int(counts.sum()) == plan.production
                          and int(counts.min()) >= cfg.min_production_per_sign,
                          "invalid regularized trace shot counts")

                    stage_totals.update(row["actual_stage_shots"])
                    discarded_total += row["discarded_shots"]

                    r_vec = result.residual.values
                    fwd_err = np.sum((c * (result.residual.forward.mean - f_true))[:, None] * g_true, axis=0)
                    fwd_err_sq = float(fwd_err @ fwd_err)
                    scale = ((c * r_vec) / 2.0)[:, None, None] ** 2
                    var_cell = scale * (1.0 - shifted_true ** 2) / counts
                    dir_var = None if a_arr is None else float(np.sum(var_cell * a_arr[None, :, None] ** 2))
                    grad = np.asarray(row["gradient"], dtype=float)
                    error = grad - target

                    n_at_min = int(np.sum(counts == cfg.min_production_per_sign))
                    n_resid_zero = int(np.sum(np.broadcast_to((r_vec == 0)[:, None, None], shape)))
                    # Count smoothed zero-variance cells (should equal n_resid_zero exactly)
                    k_p = np.asarray(result.pilots.positive_counts, dtype=float)
                    m_p = np.asarray(result.pilots.shots, dtype=float)
                    q_lap = (k_p + 1.0) / (m_p + 2.0)
                    v_lap = np.asarray(result.pilots.gradient_scale_squared, dtype=float) * (4.0 * q_lap * (1.0 - q_lap))
                    n_reg_zero = int(np.sum(v_lap == 0.0))

                    new_rows.append({
                        "budget": budget,
                        "seed": seed,
                        "checkpoint": index,
                        "repeat": repeat,
                        "method": method.value,
                        "mse": float(error @ error),
                        "conditional_mse": float(fwd_err_sq + np.sum(var_cell)),
                        "fwd_err_sq": fwd_err_sq,
                        "true_var": float(np.sum(var_cell)),
                        "directional_variance": dir_var,
                        "runtime_seconds": elapsed,
                        "stages": row["actual_stage_shots"],
                        "discarded_shots": row["discarded_shots"],
                        "n_at_min": n_at_min,
                        "n_resid_zero": n_resid_zero,
                        "n_reg_zero": n_reg_zero,
                        "n_naive_zero": int(np.sum(result.pilots.trace_point == 0.0)),
                        "allocation_status": row["allocation"]["status"],
                        "fallback": False,
                        "at_reference": row["allocation"]["shots"] == row["allocation"]["reference"],
                        "shots": row["allocation"]["shots"],
                    })

    wall_seconds = perf_counter() - t_start

    # Attach directional increase indicators vs Phase 19 uniform comparators.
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

    all_methods = [m.value for m in Method] + [STATIC, REG_REF.value, REG_PRAC.value]
    all_rows = p19_rows + p20a2_rows + new_rows
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(seeds), size=(BOOTSTRAP_REPLICATES, len(seeds)))

    methods_csv = []
    paired_csv = []
    by_budget = {}

    for budget in BUDGETS:
        comb_b = [r for r in all_rows if r["budget"] == budget]
        blocks = {}
        stats = {}
        for mval in all_methods:
            arm = [r for r in comb_b if r["method"] == mval]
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
            inc_m = rates(r[f"increase_vs_{MATCHED.value}"] for r in arm)
            inc_p = rates(r[f"increase_vs_{PRACTICAL.value}"] for r in arm)
            src = ("new_phase20a3" if mval in (REG_REF.value, REG_PRAC.value)
                   else "reused_phase20a2" if mval == STATIC
                   else "reused_phase19")
            n_at_min_mean = float(np.mean([r["n_at_min"] for r in arm])) if "n_at_min" in arm[0] else ""
            n_reg_zero_mean = float(np.mean([r["n_reg_zero"] for r in arm])) if "n_reg_zero" in arm[0] else ""
            n_naive_zero_mean = float(np.mean([r["n_naive_zero"] for r in arm])) if "n_naive_zero" in arm[0] else ""
            stat = {
                "metrics": {k: interval(v, draws) for k, v in seed_vals.items()},
                "rounds": len(arm),
                "shots": sum(stages.values()),
                "discarded_shots": sum(r["discarded_shots"] for r in arm),
                "production_per_round": stages["production"] / len(arm),
                "n_at_min_mean": n_at_min_mean,
                "n_reg_zero_mean": n_reg_zero_mean,
                "n_naive_zero_mean": n_naive_zero_mean,
                "increases_vs_matched_uniform": inc_m,
                "increases_vs_practical_uniform": inc_p,
                "source": src,
            }
            stats[mval] = stat
            flat = {
                "budget": budget,
                "method": mval,
                "source": src,
                "rounds": stat["rounds"],
                "shots": stat["shots"],
                "discarded_shots": stat["discarded_shots"],
                "production_per_round": stat["production_per_round"],
                "n_at_min_mean": n_at_min_mean,
                "n_reg_zero_mean": n_reg_zero_mean,
                "n_naive_zero_mean": n_naive_zero_mean,
            }
            for metric in METRICS:
                for field_name, val in stat["metrics"][metric].items():
                    flat[f"{metric}_{field_name}"] = val
            flat["inc_vs_matched_events"] = inc_m["events"]
            flat["inc_vs_matched_eligible"] = inc_m["eligible"]
            flat["inc_vs_matched_rate"] = inc_m["rate"]
            flat["inc_vs_practical_events"] = inc_p["events"]
            flat["inc_vs_practical_eligible"] = inc_p["eligible"]
            flat["inc_vs_practical_rate"] = inc_p["rate"]
            methods_csv.append(flat)

        contrast_pairs = [
            (REG_REF.value, Method.TRACE_REFERENCE.value),
            (REG_PRAC.value, Method.PRACTICAL_TRACE.value),
            (REG_PRAC.value, PRACTICAL.value),
            (REG_PRAC.value, STATIC),
            (GUARD.value, REG_REF.value),
            (GUARD.value, REG_PRAC.value),
            (REG_REF.value, MATCHED.value),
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

        by_budget[str(budget)] = {"methods": stats, "paired": paired_budget}

    total_new_shots = int(sum(stage_totals.values()))
    check(total_new_shots == sum(BUDGETS) * len(manifest["anchors"]) * REPEATS * len(NEW_METHODS),
          "total new shot accounting mismatch")

    output.mkdir(parents=True, exist_ok=True)
    run_manifest = {
        "phase": "20A3",
        "new_methods": [m.value for m in NEW_METHODS],
        "estimator": "q_hat = (k + 1) / (n + 2), var_smooth = 4 * q_hat * (1 - q_hat)",
        "source_phase19_manifest_sha256": digest(file_bytes(SWEEP_DIR / "manifest.json")),
        "source_phase19_verified_sha256": digest(file_bytes(SWEEP_DIR / "verified.json")),
        "source_phase20a2_manifest_sha256": digest(file_bytes(P20A2_DIR / "manifest.json")),
        "budgets": list(BUDGETS),
        "anchors": len(manifest["anchors"]),
        "repeats": REPEATS,
        "new_measured_rounds": len(new_rows),
        "new_sampled_shots": total_new_shots,
        "new_stage_shots": dict(stage_totals),
        "new_discarded_shots": discarded_total,
        "reused_phase19_rounds": len(p19_rows),
        "reused_phase20a2_rounds": len(p20a2_rows),
        "summed_round_runtime_seconds": total_runtime_s,
        "wall_seconds": wall_seconds,
        "test_scoring_calls": 0,
        "runtime_caveat": (
            "Regularized trace runtimes were collected in a separate execution session "
            "from Phase 19 and Phase 20A2."
        ),
    }
    (output / "manifest.json").write_bytes(encoded(run_manifest))
    records_bytes = json.dumps(new_rows, separators=(",", ":"), allow_nan=False).encode()
    (output / "records.json.gz").write_bytes(gzip.compress(records_bytes, compresslevel=2, mtime=0))
    _write_csv(output / "methods.csv", methods_csv)
    _write_csv(output / "paired.csv", paired_csv)
    summary = {
        "manifest": run_manifest,
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "replicates": BOOTSTRAP_REPLICATES,
            "unit": "whole seed block (3 checkpoints x 10 repeats)",
            "level": 0.95,
        },
        "by_budget": by_budget,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "new_measured_rounds": run_manifest["new_measured_rounds"],
        "new_sampled_shots": run_manifest["new_sampled_shots"],
        "new_stage_shots": run_manifest["new_stage_shots"],
        "new_discarded_shots": run_manifest["new_discarded_shots"],
        "wall_seconds": round(wall_seconds, 2),
        "output": output.as_posix(),
    }, indent=2))
    return summary


if __name__ == "__main__":
    run_phase20a3()
