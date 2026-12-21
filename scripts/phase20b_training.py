"""Phase 20B end-to-end WDBC training comparison (locked test set untouched).

Compares Guarded, Static Weighted, Practical Regularized Trace, and Practical Uniform
at 5,000 and 10,000 all-in shots/round with paired splits, partitions, initializations,
and minibatch streams.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from foqfl.config import BaselineMethod, Method, RunConfig
from foqfl.data import load_wdbc, preprocess, split_wdbc
from foqfl.federated import draw_round_batches, measure_round
from foqfl.fixed_states import _interval_audit
from foqfl.gradients import coefficients
from foqfl.partitions import Partition, partition
from foqfl.quantum import simulation_scope
from foqfl.randomness import Stream, rng
from foqfl.training import (
    EVALUATION_DRAW,
    EVALUATION_SIZE,
    FALLBACKS,
    validation_metrics,
    validation_pools,
)

from .build_manuscript import check, digest, encoded, file_bytes

OUTPUT = Path("results/phase20b-training")
BUDGETS = (5000, 10000)
SEEDS = (101, 102, 103, 104, 105, 106, 107, 108, 109, 110)
METHODS = (
    Method.GUARDED,
    BaselineMethod.STATIC_WEIGHTED,
    BaselineMethod.PRACTICAL_REGULARIZED_TRACE,
    Method.PRACTICAL_UNIFORM,
)
ROUNDS = 30
BOOTSTRAP_SEED = 20020
BOOTSTRAP_REPLICATES = 20_000


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _base_config(budget: int, seeds: tuple[int, ...], rounds: int) -> RunConfig:
    return RunConfig(
        dataset="wdbc",
        clients=3,
        batch_size=1,
        qubits=4,
        angles=8,
        rounds=rounds,
        seeds=seeds,
        label_skew_alpha=0.1,
        learning_rate=0.1,
        shots_per_round=budget,
        forward_shots=32,
        proxy_examples=2,
        proxy_forward_shots=16,
        proxy_shots_per_sign=3,
        direction_threshold=1e-10,
        pilot_shots_per_sign=8,
        min_production_per_sign=2,
    )


def _eval_validation(rows, theta: np.ndarray) -> dict:
    with simulation_scope() as scope:
        f = scope.exact.f(rows.angles, theta)
        stats = scope.stats
    metrics = validation_metrics(rows.labels, (1.0 + f) / 2.0)
    loss = float(np.mean(0.5 * (f - rows.labels) ** 2))
    return {
        **metrics,
        "loss": loss,
        "exact_settings": stats.diagnostic_settings,
    }


def _bootstrap_ci(values: np.ndarray, draws: np.ndarray) -> dict:
    arr = np.asarray(values, dtype=float)
    low, high = np.quantile(arr[draws].mean(axis=1), [0.025, 0.975])
    return {"mean": float(arr.mean()), "low": float(low), "high": float(high)}


def _method_order(seed: int, budget: int, round_index: int, methods) -> tuple:
    offset = (seed + round_index + BUDGETS.index(budget)) % len(methods)
    return methods[offset:] + methods[:offset]


def run_experiment(output: Path = OUTPUT, *, seeds: tuple[int, ...] = SEEDS,
                   budgets: tuple[int, ...] = BUDGETS, rounds: int = ROUNDS,
                   mode: str = "full") -> dict:
    protocol = {
        "phase": "20B",
        "mode": mode,
        "design": "paired end-to-end WDBC training on disjoint train / val_proxy / val_eval splits",
        "budgets": list(budgets),
        "methods": [m.value for m in METHODS],
        "seeds": list(seeds),
        "rounds": rounds,
        "partition": Partition.DIRICHLET.value,
        "label_skew_alpha": 0.1,
        "learning_rate": 0.1,
        "clients": 3,
        "batch_size": 1,
        "forward_shots": 32,
        "pilot_shots_per_sign": 8,
        "proxy_examples": 2,
        "proxy_forward_shots": 16,
        "proxy_shots_per_sign": 3,
        "min_production_per_sign": 2,
        "evaluation_size": EVALUATION_SIZE,
        "evaluation_draw": EVALUATION_DRAW,
        "primary_endpoint": "final_round_validation_average_precision",
        "secondary_endpoints": [
            "macro_f1", "malignant_recall", "loss",
            "mean_directional_variance", "certificate_violations",
            "fallback_rate", "total_shots", "training_seconds",
        ],
        "selection_rule": "none (predeclared retrospective exploratory comparison; no tuning on outcomes)",
        "locked_test_access": False,
        "exposure_disclosure": (
            "Earlier Phases 15-19 already exposed WDBC rows across development splits. "
            "All Phase 20B evaluations use validation splits only (split.test is never transformed or scored) "
            "and must be interpreted as exploratory retrospective evidence."
        ),
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "replicates": BOOTSTRAP_REPLICATES,
            "level": 0.95,
            "unit": "whole training seed",
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    protocol_path.write_bytes(encoded(protocol))

    source = load_wdbc()
    t_start = perf_counter()
    seed_rows = []
    curve_rows = []
    stage_totals = Counter()
    total_eval_settings = 0
    total_diag_settings = 0
    total_discarded = 0

    for budget in budgets:
        cfg = _base_config(budget, seeds, rounds)
        for seed in seeds:
            split = split_wdbc(source, seed)
            prepared = preprocess(source, split)
            # Verify train / validation / test remain strictly disjoint.
            check(np.intersect1d(split.test, prepared.train.indices).size == 0, "test leakage in train")
            check(np.intersect1d(split.test, prepared.validation.indices).size == 0, "test leakage in val")
            data, eval_rows = validation_pools(prepared, cfg, seed)
            check(np.intersect1d(eval_rows.indices, data.validation.indices).size == 0,
                  "val_eval overlaps val_proxy")
            check(np.intersect1d(eval_rows.indices, split.test).size == 0,
                  "val_eval overlaps locked test")

            hospitals = partition(data.train, Partition.DIRICHLET, seed, cfg.clients,
                                  alpha=cfg.label_skew_alpha).hospitals
            sizes = np.array([len(site.rows.labels) for site in hospitals], dtype=float)
            weights = sizes / sizes.sum()
            client = np.repeat(np.arange(cfg.clients), cfg.batch_size)
            c, _, _ = coefficients(client, weights)
            init_theta = rng(seed, Stream.INITIALIZATION, 0).uniform(-0.5, 0.5, cfg.angles)

            # Independent trajectories per method starting from identical theta_0.
            thetas = {m: init_theta.copy() for m in METHODS}
            init_val = _eval_validation(eval_rows, init_theta)
            total_eval_settings += init_val["exact_settings"]

            arm_accum = {
                m: {
                    "training_seconds": 0.0,
                    "shots": 0,
                    "discarded_shots": 0,
                    "stages": Counter(),
                    "fallbacks": 0,
                    "covered_events": 0,
                    "covered_eligible": 0,
                    "cert_violations": 0,
                    "dir_vars": [],
                    "batch_digests": [],
                    "curve": [{"update": 0, "ap": init_val["average_precision"],
                               "macro_f1": init_val["macro_f1"],
                               "recall": init_val["malignant_recall"],
                               "loss": init_val["loss"]}],
                }
                for m in METHODS
            }

            for r in range(rounds):
                batches = draw_round_batches(cfg, hospitals, seed, r)
                x_batch = np.concatenate([b.angles for b in batches])
                order = _method_order(seed, budget, r, METHODS)
                round_dir_unit = None
                pending_dir_var = {}

                for m in order:
                    started = perf_counter()
                    with simulation_scope() as scope:
                        res = measure_round(scope.sampled, cfg, data, hospitals, thetas[m], seed, m, round_index=r)
                        stats = scope.stats
                    elapsed = perf_counter() - started
                    s = res.summary
                    check(stats.measurement_shots == res.ledger.total_shots == budget,
                          "shot accounting mismatch")
                    check(stats.diagnostic_settings == 0, "policy used diagnostic settings")
                    thetas[m] = np.asarray(s["theta_new"], dtype=float)

                    acc = arm_accum[m]
                    acc["training_seconds"] += elapsed
                    acc["shots"] += s["total_shots"]
                    acc["discarded_shots"] += s["discarded_shots"]
                    acc["stages"].update(s["actual_stage_shots"])
                    acc["batch_digests"].append(s["batch_digest"])
                    stage_totals.update(s["actual_stage_shots"])
                    total_discarded += s["discarded_shots"]
                    if s["allocation"]["status"] in FALLBACKS:
                        acc["fallbacks"] += 1

                    # Offline exact directional variance and certificate audit along THIS method's own state.
                    # For Guarded, also record simultaneous coefficient coverage & certificate violations.
                    with simulation_scope() as scope:
                        shifted = scope.exact.shifted(x_batch, np.asarray(s["theta_old"], dtype=float))
                        d_stats = scope.stats
                    total_diag_settings += d_stats.diagnostic_settings
                    if m == Method.GUARDED:
                        round_dir_unit = s["direction"]["unit"]
                        if res.pilots is not None and s["direction"]["defined"]:
                            audit = _interval_audit(
                                res.pilots, shifted, np.asarray(round_dir_unit, dtype=float), s["allocation"]
                            )
                            if audit["protected_family_covered"] is not None:
                                acc["covered_eligible"] += 1
                                if audit["protected_family_covered"]:
                                    acc["covered_events"] += 1
                                    if audit["covered_guard_violation"]:
                                        acc["cert_violations"] += 1
                    counts = np.asarray(s["allocation"]["shots"], dtype=float).reshape(len(x_batch), cfg.angles, 2)
                    scale = ((c * res.residual.values) / 2.0)[:, None, None] ** 2
                    pending_dir_var[m] = scale * (1.0 - shifted ** 2) / counts

                    val = _eval_validation(eval_rows, thetas[m])
                    total_eval_settings += val["exact_settings"]
                    acc["curve"].append({
                        "update": r + 1,
                        "ap": val["average_precision"],
                        "macro_f1": val["macro_f1"],
                        "recall": val["malignant_recall"],
                        "loss": val["loss"],
                    })

                # After all methods complete round r, project own-state variance onto Guarded's round direction.
                if round_dir_unit is not None:
                    a_arr = np.asarray(round_dir_unit, dtype=float)
                    for m, var_cell in pending_dir_var.items():
                        arm_accum[m]["dir_vars"].append(float(np.sum(var_cell * a_arr[None, :, None] ** 2)))

            # Verify identical minibatch sequence across all 4 methods.
            ref_digests = arm_accum[METHODS[0]]["batch_digests"]
            for m in METHODS[1:]:
                check(arm_accum[m]["batch_digests"] == ref_digests, "batch streams diverged across methods")

            for m in METHODS:
                acc = arm_accum[m]
                final = acc["curve"][-1]
                seed_rows.append({
                    "budget": budget,
                    "seed": seed,
                    "method": m.value,
                    "rounds": rounds,
                    "total_shots": acc["shots"],
                    "discarded_shots": acc["discarded_shots"],
                    "final_ap": final["ap"],
                    "final_macro_f1": final["macro_f1"],
                    "final_recall": final["recall"],
                    "final_loss": final["loss"],
                    "mean_dir_var": float(np.mean(acc["dir_vars"])) if acc["dir_vars"] else None,
                    "fallback_events": acc["fallbacks"],
                    "fallback_rate": acc["fallbacks"] / rounds,
                    "covered_events": acc["covered_events"],
                    "covered_eligible": acc["covered_eligible"],
                    "cert_violations": acc["cert_violations"],
                    "training_seconds": acc["training_seconds"],
                    "client_weights": json.dumps(weights.tolist()),
                })
                for pt in acc["curve"]:
                    curve_rows.append({
                        "budget": budget,
                        "seed": seed,
                        "method": m.value,
                        **pt,
                    })

    wall_seconds = perf_counter() - t_start

    # Summarize per budget & method + paired whole-seed bootstrap CIs.
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(seeds), size=(BOOTSTRAP_REPLICATES, len(seeds)))
    metric_keys = ("final_ap", "final_macro_f1", "final_recall", "final_loss", "mean_dir_var", "training_seconds")
    methods_csv = []
    paired_csv = []
    summary_by_budget = {}

    for budget in budgets:
        b_rows = [r for r in seed_rows if r["budget"] == budget]
        blocks = {}
        m_summary = {}
        for m in METHODS:
            arm = [r for r in b_rows if r["method"] == m.value]
            arm.sort(key=lambda r: r["seed"])
            vals = {k: np.array([r[k] for r in arm], dtype=float) for k in metric_keys}
            blocks[m.value] = vals
            cis = {k: _bootstrap_ci(vals[k], draws) for k in metric_keys}
            fb = sum(r["fallback_events"] for r in arm)
            cov_e = sum(r["covered_events"] for r in arm)
            cov_el = sum(r["covered_eligible"] for r in arm)
            cv = sum(r["cert_violations"] for r in arm)
            shots_sum = sum(r["total_shots"] for r in arm)
            disc_sum = sum(r["discarded_shots"] for r in arm)
            m_summary[m.value] = {
                "metrics": cis,
                "total_shots": shots_sum,
                "discarded_shots": disc_sum,
                "fallbacks": fb,
                "fallback_rate": fb / (len(seeds) * rounds),
                "covered_events": cov_e,
                "covered_eligible": cov_el,
                "cert_violations": cv,
            }
            flat = {
                "budget": budget,
                "method": m.value,
                "seeds": len(seeds),
                "rounds_per_seed": rounds,
                "total_shots": shots_sum,
                "discarded_shots": disc_sum,
                "fallbacks": fb,
                "fallback_rate": fb / (len(seeds) * rounds),
                "covered_events": cov_e,
                "covered_eligible": cov_el,
                "cert_violations": cv,
            }
            for k in metric_keys:
                for fld, v in cis[k].items():
                    flat[f"{k}_{fld}"] = v
            methods_csv.append(flat)

        paired_b = {}
        contrast_pairs = [
            (Method.GUARDED.value, BaselineMethod.STATIC_WEIGHTED.value),
            (Method.GUARDED.value, BaselineMethod.PRACTICAL_REGULARIZED_TRACE.value),
            (Method.GUARDED.value, Method.PRACTICAL_UNIFORM.value),
            (BaselineMethod.STATIC_WEIGHTED.value, Method.PRACTICAL_UNIFORM.value),
            (BaselineMethod.PRACTICAL_REGULARIZED_TRACE.value, Method.PRACTICAL_UNIFORM.value),
            (BaselineMethod.STATIC_WEIGHTED.value, BaselineMethod.PRACTICAL_REGULARIZED_TRACE.value),
        ]
        for a, b in contrast_pairs:
            cname = f"{a}_minus_{b}"
            cres = {k: _bootstrap_ci(blocks[a][k] - blocks[b][k], draws) for k in metric_keys}
            paired_b[cname] = cres
            prow = {"budget": budget, "contrast": cname}
            for k in metric_keys:
                for fld, v in cres[k].items():
                    prow[f"{k}_{fld}"] = v
            paired_csv.append(prow)

        summary_by_budget[str(budget)] = {"methods": m_summary, "paired": paired_b}

    # Mean curves across seeds.
    mean_curves = []
    for budget in budgets:
        for m in METHODS:
            for u in range(rounds + 1):
                pts = [c for c in curve_rows if c["budget"] == budget and c["method"] == m.value and c["update"] == u]
                mean_curves.append({
                    "budget": budget,
                    "method": m.value,
                    "update": u,
                    "ap_mean": float(np.mean([p["ap"] for p in pts])),
                    "macro_f1_mean": float(np.mean([p["macro_f1"] for p in pts])),
                    "recall_mean": float(np.mean([p["recall"] for p in pts])),
                    "loss_mean": float(np.mean([p["loss"] for p in pts])),
                })

    total_shots = int(sum(stage_totals.values()))
    check(total_shots == sum(budgets) * len(seeds) * len(METHODS) * rounds, "total shot mismatch")

    manifest = {
        "phase": "20B",
        "mode": mode,
        "protocol_sha256": digest(file_bytes(protocol_path)),
        "budgets": list(budgets),
        "methods": [m.value for m in METHODS],
        "seeds": list(seeds),
        "rounds": rounds,
        "total_measured_rounds": len(seed_rows) * rounds,
        "total_training_shots": total_shots,
        "stage_shots": dict(stage_totals),
        "discarded_shots": total_discarded,
        "offline_eval_exact_settings": total_eval_settings,
        "offline_diag_exact_settings": total_diag_settings,
        "test_scoring_calls": 0,
        "wall_seconds": wall_seconds,
    }
    (output / "manifest.json").write_bytes(encoded(manifest))
    _write_csv(output / "seed-results.csv", seed_rows)
    _write_csv(output / "methods.csv", methods_csv)
    _write_csv(output / "paired.csv", paired_csv)
    _write_csv(output / "curves-mean.csv", mean_curves)
    summary = {"manifest": manifest, "by_budget": summary_by_budget}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "mode": mode,
        "total_measured_rounds": manifest["total_measured_rounds"],
        "total_training_shots": total_shots,
        "stage_shots": dict(stage_totals),
        "discarded_shots": total_discarded,
        "wall_seconds": round(wall_seconds, 2),
        "output": output.as_posix(),
    }, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "run"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "smoke":
        out = args.output or Path("results/phase20b-training-smoke")
        run_experiment(out, seeds=(101,), budgets=(5000,), rounds=3, mode="smoke")
    else:
        out = args.output or OUTPUT
        run_experiment(out, seeds=SEEDS, budgets=BUDGETS, rounds=ROUNDS, mode="full")


if __name__ == "__main__":
    main()
