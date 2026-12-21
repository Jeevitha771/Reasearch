"""Phase 20D robustness evaluation: non-IID partitions & heterogeneous quantum noise.

Covers IID, moderately non-IID (Dirichlet alpha=0.5), strongly non-IID (Dirichlet alpha=0.1),
oncology-skewed ideal, oncology-skewed aligned noise, and oncology-skewed reversed noise.
Locked test set is never transformed or scored.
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
from foqfl.federated import _audit_ledger, _expected_records, draw_round_batches
from foqfl.fixed_states import _interval_audit
from foqfl.gradients import coefficients, estimate_gradient, sample_forward, sample_shifts
from foqfl.partitions import Partition, partition
from foqfl.protection import laplace_trace_point, sample_protected_direction, summarize_pilots
from foqfl.quantum import ReadoutNoise, simulation_scope
from foqfl.randomness import Stream, rng
from foqfl.scheduler import allocate, static_weighted_counts
from foqfl.sampling import Stage
from foqfl.stress_noise import (
    READOUT_NOISE,
    SiteSampler,
    check_noise,
    mixed_scopes,
    noisy_expectations,
    site_noise,
)
from foqfl.training import (
    EVALUATION_DRAW,
    EVALUATION_SIZE,
    FALLBACKS,
    validation_metrics,
    validation_pools,
)

from .build_manuscript import check, digest, encoded, file_bytes

OUTPUT = Path("results/phase20d-robustness")
BUDGET = 5000
SEEDS = (101, 102, 103, 104, 105)
ROUNDS = 20
METHODS = (
    Method.GUARDED,
    BaselineMethod.STATIC_WEIGHTED,
    BaselineMethod.PRACTICAL_REGULARIZED_TRACE,
    Method.PRACTICAL_UNIFORM,
)
CONDITIONS = (
    {"name": "iid_ideal", "partition": Partition.IID, "alpha": 0.1, "noise": None},
    {"name": "mod_noniid_ideal", "partition": Partition.DIRICHLET, "alpha": 0.5, "noise": None},
    {"name": "strong_noniid_ideal", "partition": Partition.DIRICHLET, "alpha": 0.1, "noise": None},
    {"name": "oncology_ideal", "partition": Partition.ONCOLOGY, "alpha": 0.1, "noise": None},
    {"name": "oncology_noise_aligned", "partition": Partition.ONCOLOGY, "alpha": 0.1, "noise": "aligned"},
    {"name": "oncology_noise_reversed", "partition": Partition.ONCOLOGY, "alpha": 0.1, "noise": "reversed"},
)
BOOTSTRAP_SEED = 20022
BOOTSTRAP_REPLICATES = 20_000


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _base_config(seeds: tuple[int, ...], rounds: int, alpha: float) -> RunConfig:
    return RunConfig(
        dataset="wdbc",
        clients=3,
        batch_size=1,
        qubits=4,
        angles=8,
        rounds=rounds,
        seeds=seeds,
        label_skew_alpha=alpha,
        learning_rate=0.1,
        shots_per_round=BUDGET,
        forward_shots=32,
        proxy_examples=2,
        proxy_forward_shots=16,
        proxy_shots_per_sign=3,
        direction_threshold=1e-10,
        pilot_shots_per_sign=8,
        min_production_per_sign=2,
    )


def _eval_ideal_validation(rows, theta: np.ndarray) -> dict:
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


def _run_round_with_sampler(sampled, cfg: RunConfig, data, hospitals, theta: np.ndarray,
                            seed: int, method, round_index: int, readout: ReadoutNoise):
    budget = cfg.budget(method)
    reference = np.asarray(budget.reference(round_index))
    batches = draw_round_batches(cfg, hospitals, seed, round_index)
    features = np.concatenate([b.angles for b in batches])
    labels = np.concatenate([b.labels for b in batches])
    client = np.repeat(np.arange(cfg.clients), cfg.batch_size)
    sizes = np.array([len(s.rows.labels) for s in hospitals], dtype=float)
    weights = sizes / sizes.sum()
    opts = dict(method=method.value, round_index=round_index, noise=readout)

    residual = sample_forward(sampled, features, theta, labels, cfg.forward_shots, client, seed, **opts)
    direction = None
    if budget.direction:
        direction = sample_protected_direction(
            sampled, data, theta, seed, **opts, examples=cfg.proxy_examples,
            forward_shots=cfg.proxy_forward_shots, shift_shots=cfg.proxy_shots_per_sign,
            threshold=cfg.direction_threshold,
        )
    pilot_summary = None
    if budget.pilots:
        pilots = sample_shifts(sampled, features, theta, cfg.pilot_shots_per_sign, client, seed,
                               **opts, stage=Stage.PILOT)
        pilot_summary = summarize_pilots(residual, pilots, client, weights, direction)

    minimum = cfg.min_production_per_sign
    if method == Method.GUARDED:
        alloc = allocate(pilot_summary.trace_point, budget.production, reference=reference,
                         minimum=minimum, mode="guarded", lower=pilot_summary.L, upper=pilot_summary.U,
                         direction_defined=direction.defined)
        shots, status = alloc.shots, alloc.status
        alloc_dict = {
            "status": status.value,
            "shots": shots.tolist(),
            "reference": reference.tolist(),
            "guard": {
                "role": "enforced",
                "passed": None if not direction.defined else bool(alloc.worst_change <= alloc.guard_tolerance),
                "worst_change": alloc.worst_change,
                "tolerance": alloc.guard_tolerance,
            },
        }
    elif method == BaselineMethod.STATIC_WEIGHTED:
        shots = static_weighted_counts(weights, budget.production, budget.cells,
                                       minimum=minimum, round_index=round_index)
        status = "unguarded"
        alloc_dict = {"status": status, "shots": shots.tolist(), "reference": reference.tolist()}
    elif method == BaselineMethod.PRACTICAL_REGULARIZED_TRACE:
        v_reg = laplace_trace_point(pilot_summary)
        alloc = allocate(v_reg, budget.production, reference=reference, minimum=minimum, mode="sqrt")
        shots, status = alloc.shots, alloc.status.value
        alloc_dict = {"status": status, "shots": shots.tolist(), "reference": reference.tolist()}
    elif method == Method.PRACTICAL_UNIFORM:
        shots, status = reference.copy(), "uniform_reference"
        alloc_dict = {"status": status, "shots": shots.tolist(), "reference": reference.tolist()}
    else:
        raise ValueError(f"unsupported method {method}")

    counts = shots.reshape(len(features), cfg.angles, 2)
    production = sample_shifts(sampled, features, theta, counts, client, seed, **opts)
    stage_shots = _audit_ledger(sampled.ledger, _expected_records(cfg, budget, counts), set(), method, round_index)
    check(sum(stage_shots.values()) == cfg.shots_per_round == sampled.ledger.total_shots,
          "shot accounting mismatch")
    gradient = estimate_gradient(residual, production, client, weights).global_gradient
    new_theta = theta - cfg.learning_rate * gradient
    return {
        "gradient": gradient,
        "theta_new": new_theta,
        "residual": residual,
        "pilots": pilot_summary,
        "direction": direction,
        "counts": counts,
        "allocation": alloc_dict,
        "stage_shots": stage_shots,
        "total_shots": sampled.ledger.total_shots,
        "features": features,
        "labels": labels,
        "client": client,
        "weights": weights,
    }


def run_phase20d(output: Path = OUTPUT, *, seeds: tuple[int, ...] = SEEDS,
                 rounds: int = ROUNDS, conditions=CONDITIONS, mode: str = "full") -> dict:
    noise_check = check_noise(seed=11)
    check(noise_check["status"] == "passed", "noise derivative check failed")

    protocol = {
        "phase": "20D",
        "mode": mode,
        "budget": BUDGET,
        "seeds": list(seeds),
        "rounds": rounds,
        "methods": [m.value for m in METHODS],
        "conditions": [{**c, "partition": c["partition"].value} for c in conditions],
        "noise_model": {
            "low_depolarizing": 0.005,
            "high_depolarizing": 0.02,
            "readout_flip": READOUT_NOISE.flip,
            "proxy_channel": "low_depolarizing (0.005) + readout_flip (0.02)",
            "diag_reference": "exact expectations in the matching ideal or heterogeneous noisy channel",
            "val_eval_reference": "ideal readout model (evaluates learned parameters cleanly)",
        },
        "locked_test_access": False,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES, "level": 0.95},
    }
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    protocol_path.write_bytes(encoded(protocol))

    source = load_wdbc()
    t_start = perf_counter()
    seed_rows = []
    stage_totals = Counter()
    total_eval_settings = 0

    for cond in conditions:
        cname = cond["name"]
        pkind = cond["partition"]
        alpha = cond["alpha"]
        nassign = cond["noise"]
        cfg = _base_config(seeds, rounds, alpha)

        for seed in seeds:
            split = split_wdbc(source, seed)
            prepared = preprocess(source, split)
            data, eval_rows = validation_pools(prepared, cfg, seed)
            check(np.intersect1d(eval_rows.indices, split.test).size == 0, "test leakage")
            hospitals = partition(data.train, pkind, seed, cfg.clients, alpha=alpha).hospitals
            sizes = np.array([len(s.rows.labels) for s in hospitals], dtype=float)
            weights = sizes / sizes.sum()
            prevalences = [float(np.mean(s.rows.labels == 1)) for s in hospitals]
            profiles = None if nassign is None else site_noise(hospitals, nassign)
            readout = ReadoutNoise(0.0) if nassign is None else READOUT_NOISE

            client = np.repeat(np.arange(cfg.clients), cfg.batch_size)
            c, _, _ = coefficients(client, weights)
            init_theta = rng(seed, Stream.INITIALIZATION, 0).uniform(-0.5, 0.5, cfg.angles)
            thetas = {m: init_theta.copy() for m in METHODS}

            acc = {
                m: {
                    "seconds": 0.0,
                    "shots": 0,
                    "mses": [],
                    "dir_vars": [],
                    "fallbacks": 0,
                    "covered_e": 0,
                    "covered_el": 0,
                    "cert_viol": 0,
                }
                for m in METHODS
            }

            with mixed_scopes() as mscopes:
                for r in range(rounds):
                    offset = (seed + r) % len(METHODS)
                    order = METHODS[offset:] + METHODS[:offset]
                    round_dir_unit = None
                    pending_dv = {}

                    for m in order:
                        theta_old = thetas[m].copy()
                        started = perf_counter()
                        if profiles is None:
                            with simulation_scope() as scope:
                                out = _run_round_with_sampler(
                                    scope.sampled, cfg, data, hospitals, theta_old, seed, m, r, readout
                                )
                                check(scope.stats.measurement_shots == BUDGET
                                      and scope.stats.diagnostic_settings == 0, "accounting mismatch")
                        else:
                            sampler = SiteSampler(mscopes, profiles)
                            out = _run_round_with_sampler(
                                sampler, cfg, data, hospitals, theta_old, seed, m, r, readout
                            )
                        elapsed = perf_counter() - started
                        thetas[m] = out["theta_new"]
                        acc[m]["seconds"] += elapsed
                        acc[m]["shots"] += out["total_shots"]
                        stage_totals.update(out["stage_shots"])
                        if out["allocation"]["status"] in FALLBACKS:
                            acc[m]["fallbacks"] += 1

                        # Offline exact reference in the matching ideal or noisy channel.
                        x_b = out["features"]
                        y_b = out["labels"]
                        if profiles is None:
                            with simulation_scope() as dscope:
                                f_ref = dscope.exact.f(x_b, theta_old)
                                sh_ref = dscope.exact.shifted(x_b, theta_old)
                        else:
                            cell_p = [profiles[int(ci)] for ci in out["client"]]
                            f_ref, sh_ref = noisy_expectations(mscopes, x_b, theta_old, cell_p)
                        g_ref = (sh_ref[..., 0] - sh_ref[..., 1]) / 2.0
                        target = np.sum((c * (f_ref - y_b))[:, None] * g_ref, axis=0)
                        err = out["gradient"] - target
                        acc[m]["mses"].append(float(err @ err))

                        if m == Method.GUARDED:
                            d = out["direction"]
                            round_dir_unit = None if d is None or not d.defined else d.unit
                            if out["pilots"] is not None and round_dir_unit is not None:
                                audit = _interval_audit(out["pilots"], sh_ref, round_dir_unit, out["allocation"])
                                if audit["protected_family_covered"] is not None:
                                    acc[m]["covered_el"] += 1
                                    if audit["protected_family_covered"]:
                                        acc[m]["covered_e"] += 1
                                        if audit["covered_guard_violation"]:
                                            acc[m]["cert_viol"] += 1

                        scale = ((c * out["residual"].values) / 2.0)[:, None, None] ** 2
                        pending_dv[m] = scale * (1.0 - sh_ref ** 2) / out["counts"]

                    if round_dir_unit is not None:
                        for m, vcell in pending_dv.items():
                            acc[m]["dir_vars"].append(float(np.sum(vcell * round_dir_unit[None, :, None] ** 2)))

            for m in METHODS:
                val = _eval_ideal_validation(eval_rows, thetas[m])
                total_eval_settings += val["exact_settings"]
                seed_rows.append({
                    "condition": cname,
                    "partition": pkind.value,
                    "alpha": alpha,
                    "noise": nassign or "ideal",
                    "seed": seed,
                    "method": m.value,
                    "rounds": rounds,
                    "total_shots": acc[m]["shots"],
                    "final_ap": val["average_precision"],
                    "final_macro_f1": val["macro_f1"],
                    "final_recall": val["malignant_recall"],
                    "final_loss": val["loss"],
                    "mean_grad_mse": float(np.mean(acc[m]["mses"])),
                    "mean_dir_var": float(np.mean(acc[m]["dir_vars"])) if acc[m]["dir_vars"] else None,
                    "fallbacks": acc[m]["fallbacks"],
                    "covered_events": acc[m]["covered_e"],
                    "covered_eligible": acc[m]["covered_el"],
                    "cert_violations": acc[m]["cert_viol"],
                    "training_seconds": acc[m]["seconds"],
                    "weights": json.dumps(weights.tolist()),
                    "prevalences": json.dumps(prevalences),
                    "profiles": json.dumps(list(profiles)) if profiles is not None else "ideal",
                })

    wall_seconds = perf_counter() - t_start

    # Summarize per condition & method + paired whole-seed bootstrap 95% CIs.
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(seeds), size=(BOOTSTRAP_REPLICATES, len(seeds)))
    metric_keys = ("final_ap", "final_macro_f1", "final_recall", "final_loss", "mean_grad_mse", "mean_dir_var", "training_seconds")
    methods_csv = []
    paired_csv = []

    for cond in conditions:
        cname = cond["name"]
        c_rows = [r for r in seed_rows if r["condition"] == cname]
        blocks = {}
        for m in METHODS:
            arm = sorted([r for r in c_rows if r["method"] == m.value], key=lambda r: r["seed"])
            vals = {k: np.array([r[k] for r in arm], dtype=float) for k in metric_keys}
            blocks[m.value] = vals
            cis = {k: _bootstrap_ci(vals[k], draws) for k in metric_keys}
            flat = {
                "condition": cname,
                "noise": cond["noise"] or "ideal",
                "method": m.value,
                "seeds": len(seeds),
                "total_shots": sum(r["total_shots"] for r in arm),
                "fallbacks": sum(r["fallbacks"] for r in arm),
                "covered_events": sum(r["covered_events"] for r in arm),
                "covered_eligible": sum(r["covered_eligible"] for r in arm),
                "cert_violations": sum(r["cert_violations"] for r in arm),
            }
            for k in metric_keys:
                for fld, v in cis[k].items():
                    flat[f"{k}_{fld}"] = v
            methods_csv.append(flat)

        for base_m in (BaselineMethod.STATIC_WEIGHTED.value, BaselineMethod.PRACTICAL_REGULARIZED_TRACE.value, Method.PRACTICAL_UNIFORM.value):
            prow = {"condition": cname, "contrast": f"{Method.GUARDED.value}_minus_{base_m}"}
            for k in metric_keys:
                ci = _bootstrap_ci(blocks[Method.GUARDED.value][k] - blocks[base_m][k], draws)
                for fld, v in ci.items():
                    prow[f"{k}_{fld}"] = v
            paired_csv.append(prow)

    total_shots = int(sum(stage_totals.values()))
    check(total_shots == BUDGET * len(conditions) * len(seeds) * len(METHODS) * rounds, "shot total mismatch")

    manifest = {
        "phase": "20D",
        "mode": mode,
        "protocol_sha256": digest(file_bytes(protocol_path)),
        "noise_check": noise_check,
        "budget": BUDGET,
        "seeds": list(seeds),
        "rounds": rounds,
        "conditions": [c["name"] for c in conditions],
        "total_measured_rounds": len(seed_rows) * rounds,
        "total_training_shots": total_shots,
        "stage_shots": dict(stage_totals),
        "discarded_shots": 0,
        "offline_eval_exact_settings": total_eval_settings,
        "test_scoring_calls": 0,
        "wall_seconds": wall_seconds,
    }
    (output / "manifest.json").write_bytes(encoded(manifest))
    _write_csv(output / "seed-results.csv", seed_rows)
    _write_csv(output / "methods.csv", methods_csv)
    _write_csv(output / "paired.csv", paired_csv)
    (output / "summary.json").write_text(json.dumps({"manifest": manifest, "methods": methods_csv, "paired": paired_csv}, indent=2), encoding="utf-8")
    print(json.dumps({
        "mode": mode,
        "total_measured_rounds": manifest["total_measured_rounds"],
        "total_training_shots": total_shots,
        "stage_shots": dict(stage_totals),
        "wall_seconds": round(wall_seconds, 2),
        "output": output.as_posix(),
    }, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "run"))
    args = parser.parse_args()
    if args.command == "smoke":
        smoke_conds = (CONDITIONS[0], CONDITIONS[4])
        run_phase20d(Path("results/phase20d-robustness-smoke"), seeds=(101,), rounds=2, conditions=smoke_conds, mode="smoke")
    else:
        run_phase20d(OUTPUT, seeds=SEEDS, rounds=ROUNDS, conditions=CONDITIONS, mode="full")


if __name__ == "__main__":
    main()
