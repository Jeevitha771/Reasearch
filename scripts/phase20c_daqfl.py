"""Phase 20C controlled DAQFL-inspired proxy comparison (locked test set untouched).

Reuses Phase 20B verified 5,000-shot end-to-end training results for Guarded,
Static Weighted, Practical Regularized Trace, and Practical Uniform.
Runs three controlled accuracy-budget arms on the exact same 10 paired seeds (101-110),
splits, partitions, initializations, and minibatch sequences:
  1. daqfl_inspired_accuracy_sum            (acc_i / sum acc, lr_eff=0.1, prod=4712)
  2. daqfl_inspired_accuracy_sum_div_clients (acc_i / (K * sum acc), lr_eff=0.1/3, prod=4712)
  3. size_weighted_same_accuracy_budget     (fixed n_i / N, lr_eff=0.1, prod=4712, pays 192 acc shots)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from foqfl.accuracy_controls import (
    ACCURACY_ROWS,
    ACCURACY_SHOTS,
    AccuracyMethod,
    run_accuracy_round,
)
from foqfl.config import BaselineMethod, Method, RunConfig
from foqfl.data import load_wdbc, preprocess, split_wdbc
from foqfl.federated import draw_round_batches
from foqfl.partitions import Partition, partition
from foqfl.quantum import simulation_scope
from foqfl.randomness import Stream, rng
from foqfl.training import (
    EVALUATION_DRAW,
    EVALUATION_SIZE,
    validation_metrics,
    validation_pools,
)

from .build_manuscript import check, digest, encoded, file_bytes

OUTPUT = Path("results/phase20c-daqfl")
P20B_DIR = Path("results/phase20b-training")
BUDGET = 5000
SEEDS = (101, 102, 103, 104, 105, 106, 107, 108, 109, 110)
ROUNDS = 30
BOOTSTRAP_SEED = 20021
BOOTSTRAP_REPLICATES = 20_000

NEW_ARMS = (
    AccuracyMethod.WEIGHTED_SUM.value,
    AccuracyMethod.CLIENT_MEAN.value,
    "size_weighted_same_accuracy_budget",
)
REUSED_ARMS = (
    Method.GUARDED.value,
    BaselineMethod.STATIC_WEIGHTED.value,
    BaselineMethod.PRACTICAL_REGULARIZED_TRACE.value,
    Method.PRACTICAL_UNIFORM.value,
)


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
    return {**metrics, "loss": loss, "exact_settings": stats.diagnostic_settings}


def _bootstrap_ci(values: np.ndarray, draws: np.ndarray) -> dict:
    arr = np.asarray(values, dtype=float)
    low, high = np.quantile(arr[draws].mean(axis=1), [0.025, 0.975])
    return {"mean": float(arr.mean()), "low": float(low), "high": float(high)}


def _load_reused_p20b(seeds: tuple[int, ...], budget: int) -> list[dict]:
    path = P20B_DIR / "seed-results.csv"
    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            if int(r["budget"]) == budget and int(r["seed"]) in seeds:
                rows.append({
                    "budget": budget,
                    "seed": int(r["seed"]),
                    "method": r["method"],
                    "source": "reused_phase20b",
                    "rounds": int(r["rounds"]),
                    "total_shots": int(r["total_shots"]),
                    "discarded_shots": int(r["discarded_shots"]),
                    "accuracy_shots": 0,
                    "final_ap": float(r["final_ap"]),
                    "final_macro_f1": float(r["final_macro_f1"]),
                    "final_recall": float(r["final_recall"]),
                    "final_loss": float(r["final_loss"]),
                    "training_seconds": float(r["training_seconds"]),
                    "effective_lr": 0.1,
                    "mean_l1_weight_shift": 0.0,
                    "all_zero_acc_fallbacks": 0,
                })
    check(len(rows) == len(seeds) * len(REUSED_ARMS), "incomplete reused Phase 20B rows")
    return rows


def run_phase20c(output: Path = OUTPUT, *, seeds: tuple[int, ...] = SEEDS,
                 rounds: int = ROUNDS, mode: str = "full") -> dict:
    protocol = {
        "phase": "20C",
        "mode": mode,
        "budget": BUDGET,
        "seeds": list(seeds),
        "rounds": rounds,
        "new_arms": list(NEW_ARMS),
        "reused_arms": list(REUSED_ARMS),
        "source_fidelity": {
            "paper_doi": "10.1109/JIOT.2025.3537614",
            "abstract_verified": True,
            "full_text_verified": False,
            "label": "DAQFL-inspired proxies (NOT exact reproductions)",
            "unresolved_items": [
                "Exact weighting equation (normalized accuracy vs softmax/threshold)",
                "Whether a 1/K client-count divisor is applied",
                "Local optimizer, local epochs, and accuracy-subset shot count",
            ],
        },
        "accuracy_subset_rule": f"{ACCURACY_ROWS} disjoint local training rows/client x {ACCURACY_SHOTS} shots/row (192 shots/round)",
        "locked_test_access": False,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES, "level": 0.95},
    }
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    protocol_path.write_bytes(encoded(protocol))

    cfg = _base_config(BUDGET, seeds, rounds)
    source = load_wdbc()
    t_start = perf_counter()

    new_rows = []
    curve_rows = []
    stage_totals = Counter()
    total_eval_settings = 0
    total_discarded = 0

    for seed in seeds:
        split = split_wdbc(source, seed)
        prepared = preprocess(source, split)
        data, eval_rows = validation_pools(prepared, cfg, seed)
        check(np.intersect1d(eval_rows.indices, split.test).size == 0, "test leakage")
        hospitals = partition(data.train, Partition.DIRICHLET, seed, cfg.clients,
                              alpha=cfg.label_skew_alpha).hospitals
        sizes = np.array([len(site.rows.labels) for site in hospitals], dtype=float)
        size_weights = sizes / sizes.sum()
        init_theta = rng(seed, Stream.INITIALIZATION, 0).uniform(-0.5, 0.5, cfg.angles)
        init_val = _eval_validation(eval_rows, init_theta)
        total_eval_settings += init_val["exact_settings"]

        thetas = {name: init_theta.copy() for name in NEW_ARMS}
        acc_state = {
            name: {
                "training_seconds": 0.0,
                "shots": 0,
                "discarded_shots": 0,
                "accuracy_shots": 0,
                "l1_shifts": [],
                "all_zero_fallbacks": 0,
                "batch_digests": [],
                "curve": [{"update": 0, "ap": init_val["average_precision"],
                           "macro_f1": init_val["macro_f1"],
                           "recall": init_val["malignant_recall"],
                           "loss": init_val["loss"]}],
            }
            for name in NEW_ARMS
        }

        for r in range(rounds):
            for name in NEW_ARMS:
                is_size_iso = name == "size_weighted_same_accuracy_budget"
                amethod = AccuracyMethod.WEIGHTED_SUM if is_size_iso else AccuracyMethod(name)
                started = perf_counter()
                summary, ledger = run_accuracy_round(cfg, hospitals, thetas[name], seed, amethod, round_index=r)
                elapsed = perf_counter() - started
                check(ledger.total_shots == BUDGET, "shot accounting mismatch")

                if is_size_iso:
                    # Controlled isolation: identical 192-shot accuracy cost & uniform 4712 production,
                    # but aggregate with fixed sample weights n_i / N instead of accuracy weights.
                    g_fixed = np.asarray(summary["size_weighted_gradient_on_same_shots"], dtype=float)
                    thetas[name] = thetas[name] - cfg.learning_rate * g_fixed
                    l1_shift = 0.0
                    disc = summary["actual_stage_shots"]["accuracy_forward"]
                else:
                    thetas[name] = np.asarray(summary["theta_new"], dtype=float)
                    w_acc = np.asarray(summary["accuracy_weights"], dtype=float)
                    l1_shift = float(np.sum(np.abs(w_acc - size_weights)))
                    disc = 0

                st = acc_state[name]
                st["training_seconds"] += elapsed
                st["shots"] += summary["total_shots"]
                st["discarded_shots"] += disc
                st["accuracy_shots"] += summary["actual_stage_shots"]["accuracy_forward"]
                st["l1_shifts"].append(l1_shift)
                st["all_zero_fallbacks"] += int(bool(summary["all_zero_fallback"]) and not is_size_iso)
                st["batch_digests"].append(summary["batch_digest"])
                stage_totals.update(summary["actual_stage_shots"])
                total_discarded += disc

                val = _eval_validation(eval_rows, thetas[name])
                total_eval_settings += val["exact_settings"]
                st["curve"].append({
                    "update": r + 1,
                    "ap": val["average_precision"],
                    "macro_f1": val["macro_f1"],
                    "recall": val["malignant_recall"],
                    "loss": val["loss"],
                })

        # Verify identical minibatch streams across the 3 new arms.
        ref_d = acc_state[NEW_ARMS[0]]["batch_digests"]
        for name in NEW_ARMS[1:]:
            check(acc_state[name]["batch_digests"] == ref_d, "batch mismatch across DAQFL arms")

        for name in NEW_ARMS:
            st = acc_state[name]
            final = st["curve"][-1]
            eff_lr = cfg.learning_rate / cfg.clients if name == AccuracyMethod.CLIENT_MEAN.value else cfg.learning_rate
            new_rows.append({
                "budget": BUDGET,
                "seed": seed,
                "method": name,
                "source": "new_phase20c",
                "rounds": rounds,
                "total_shots": st["shots"],
                "discarded_shots": st["discarded_shots"],
                "accuracy_shots": st["accuracy_shots"],
                "final_ap": final["ap"],
                "final_macro_f1": final["macro_f1"],
                "final_recall": final["recall"],
                "final_loss": final["loss"],
                "training_seconds": st["training_seconds"],
                "effective_lr": eff_lr,
                "mean_l1_weight_shift": float(np.mean(st["l1_shifts"])),
                "all_zero_acc_fallbacks": st["all_zero_fallbacks"],
            })
            for pt in st["curve"]:
                curve_rows.append({"budget": BUDGET, "seed": seed, "method": name, **pt})

    wall_seconds = perf_counter() - t_start
    reused_rows = _load_reused_p20b(seeds, BUDGET) if mode == "full" else []
    all_rows = reused_rows + new_rows
    all_methods = (list(REUSED_ARMS) + list(NEW_ARMS)) if mode == "full" else list(NEW_ARMS)

    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(seeds), size=(BOOTSTRAP_REPLICATES, len(seeds)))
    metric_keys = ("final_ap", "final_macro_f1", "final_recall", "final_loss", "training_seconds")

    blocks = {}
    methods_csv = []
    for mval in all_methods:
        arm = sorted([r for r in all_rows if r["method"] == mval], key=lambda r: r["seed"])
        vals = {k: np.array([r[k] for r in arm], dtype=float) for k in metric_keys}
        blocks[mval] = vals
        cis = {k: _bootstrap_ci(vals[k], draws) for k in metric_keys}
        flat = {
            "budget": BUDGET,
            "method": mval,
            "source": arm[0]["source"],
            "effective_lr": arm[0]["effective_lr"],
            "seeds": len(seeds),
            "total_shots": sum(r["total_shots"] for r in arm),
            "accuracy_shots": sum(r["accuracy_shots"] for r in arm),
            "discarded_shots": sum(r["discarded_shots"] for r in arm),
            "mean_l1_weight_shift": float(np.mean([r["mean_l1_weight_shift"] for r in arm])),
            "all_zero_acc_fallbacks": sum(r["all_zero_acc_fallbacks"] for r in arm),
        }
        for k in metric_keys:
            for fld, v in cis[k].items():
                flat[f"{k}_{fld}"] = v
        methods_csv.append(flat)

    paired_csv = []
    if mode == "full":
        contrasts = [
            (AccuracyMethod.WEIGHTED_SUM.value, "size_weighted_same_accuracy_budget"),
            (AccuracyMethod.WEIGHTED_SUM.value, AccuracyMethod.CLIENT_MEAN.value),
            (AccuracyMethod.WEIGHTED_SUM.value, Method.PRACTICAL_UNIFORM.value),
            (Method.GUARDED.value, AccuracyMethod.WEIGHTED_SUM.value),
            (BaselineMethod.STATIC_WEIGHTED.value, AccuracyMethod.WEIGHTED_SUM.value),
            (BaselineMethod.PRACTICAL_REGULARIZED_TRACE.value, AccuracyMethod.WEIGHTED_SUM.value),
            ("size_weighted_same_accuracy_budget", Method.PRACTICAL_UNIFORM.value),
            (Method.GUARDED.value, AccuracyMethod.CLIENT_MEAN.value),
        ]
        for a, b in contrasts:
            row_p = {"budget": BUDGET, "contrast": f"{a}_minus_{b}"}
            for k in metric_keys:
                ci = _bootstrap_ci(blocks[a][k] - blocks[b][k], draws)
                for fld, v in ci.items():
                    row_p[f"{k}_{fld}"] = v
            paired_csv.append(row_p)

    new_shots = int(sum(stage_totals.values()))
    check(new_shots == BUDGET * len(seeds) * len(NEW_ARMS) * rounds, "shot accounting mismatch")

    manifest = {
        "phase": "20C",
        "mode": mode,
        "protocol_sha256": digest(file_bytes(protocol_path)),
        "budget": BUDGET,
        "seeds": list(seeds),
        "rounds": rounds,
        "new_measured_rounds": len(new_rows) * rounds,
        "new_sampled_shots": new_shots,
        "new_stage_shots": dict(stage_totals),
        "new_discarded_shots": total_discarded,
        "reused_phase20b_rounds": len(reused_rows) * rounds,
        "offline_eval_exact_settings": total_eval_settings,
        "test_scoring_calls": 0,
        "wall_seconds": wall_seconds,
    }
    (output / "manifest.json").write_bytes(encoded(manifest))
    _write_csv(output / "seed-results.csv", all_rows)
    _write_csv(output / "methods.csv", methods_csv)
    _write_csv(output / "paired.csv", paired_csv)
    (output / "summary.json").write_text(json.dumps({"manifest": manifest, "methods": methods_csv, "paired": paired_csv}, indent=2), encoding="utf-8")
    print(json.dumps({
        "mode": mode,
        "new_measured_rounds": manifest["new_measured_rounds"],
        "new_sampled_shots": new_shots,
        "new_stage_shots": dict(stage_totals),
        "new_discarded_shots": total_discarded,
        "wall_seconds": round(wall_seconds, 2),
        "output": output.as_posix(),
    }, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "run"))
    args = parser.parse_args()
    if args.command == "smoke":
        run_phase20c(Path("results/phase20c-daqfl-smoke"), seeds=(101,), rounds=2, mode="smoke")
    else:
        run_phase20c(OUTPUT, seeds=SEEDS, rounds=ROUNDS, mode="full")


if __name__ == "__main__":
    main()
